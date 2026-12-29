"""Parallel/vanilla forward orchestration. No parameters or persistent decoding cache.

Read the K-pass loop alongside report section 7: complete seed, shifted feedback,
complete cycle, final-head supervision. Exact recurrence belongs in decoding.py.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.profiler import record_function

from lookahead_tf.policy import feedback_pass_weights, validate_mode
from loop_transformer_backends.gate_diagnostics import gate_scope

from .attention import AttentionPlan
from .losses import PassLosses, align_targets, future_token_terms
from .state import LookaheadOutput, PassOutput, SequenceMetadata, resolve_metadata

if TYPE_CHECKING:
    from .model import LookaheadTransformer


def forward(
    model: LookaheadTransformer,
    input_ids: Tensor,
    labels: Tensor | None = None,
    *,
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    segment_ids: Tensor | None = None,
    mode: str | None = None,
    labels_are_next_tokens: bool = False,
    z_loss_coefficient: float = 0.0,
    output_intermediate_states: bool = False,
    evaluation_diagnostics: bool = False,
) -> LookaheadOutput:
    if evaluation_diagnostics and (model.training or labels is None):
        raise ValueError("evaluation_diagnostics requires eval mode and labels")
    policy = model.lookahead_config
    mode = validate_mode(policy.mode if mode is None else mode)
    if (mode == "parallel" and model.training and labels is not None and policy.future_loss_weight
            and policy.future_gradient_mode != "all" and model.config.tie_word_embeddings):
        raise ValueError("Isolated future gradient routing requires untied input and output embeddings")
    if evaluation_diagnostics and mode != "parallel":
        raise ValueError("evaluation_diagnostics requires parallel mode")
    if not math.isfinite(z_loss_coefficient) or z_loss_coefficient < 0:
        raise ValueError("z_loss_coefficient must be finite and nonnegative")
    if mode == "parallel":
        model.validate_execution_device(input_ids.device)
    metadata = resolve_metadata(input_ids, attention_mask, position_ids, segment_ids)
    plan = AttentionPlan(metadata, policy.attention_backend)
    embeddings = model.get_input_embeddings()(input_ids)
    num_passes = policy.num_passes if mode == "parallel" else 1
    losses = None
    if labels is not None:
        targets = align_targets(
            labels,
            attention_mask=metadata.valid,
            document_ids=metadata.documents,
            labels_are_next_tokens=labels_are_next_tokens,
        )
        losses = PassLosses(targets, num_passes, policy.feedback_loss_weight, z_loss_coefficient)

    if mode == "vanilla":
        with record_function("lookahead/vanilla"):
            hidden, _ = model.backbone.run_hidden(embeddings, plan=plan)
            logits = model.get_output_embeddings()(hidden)
        if losses is not None:
            losses.add(logits)
        output = LookaheadOutput(logits=logits, hidden_states=hidden)
    else:
        output = parallel_forward(
            model,
            embeddings,
            plan,
            losses,
            output_intermediate_states=output_intermediate_states,
            evaluation_diagnostics=evaluation_diagnostics,
        )
    if losses is not None:
        losses.attach(output)
    return output


def feedback_inputs(
    model: LookaheadTransformer,
    embeddings: Tensor,
    previous_hidden: Tensor,
    metadata: SequenceMetadata,
    pass_number: int = 2,
) -> Tensor:
    """U^(k): shift H^(k-1) between valid tokens; restore plain E at document starts."""
    with gate_scope("fbw_input", pass_number, metadata.valid & ~metadata.starts):
        fused = model.feedback_from_states(metadata.shift(previous_hidden), embeddings)
    return torch.where(metadata.starts.unsqueeze(-1), embeddings, fused)


def project_future_states(head: torch.nn.Module, states: Tensor, gradient_mode: str) -> Tensor:
    """Preserve the auxiliary logits while isolating its gradient destinations."""
    if gradient_mode == "all":
        return head(states)
    if gradient_mode == "head_only":
        return head(states.detach())
    if gradient_mode == "states_only":
        # Functional substitution leaves the actual head trainable for NTP.
        # Include buffers for strict matching if another head provides them.
        detached = {name: parameter.detach() for name, parameter in head.named_parameters()}
        detached.update(dict(head.named_buffers()))
        return torch.func.functional_call(head, detached, (states,), strict=True)
    raise ValueError(f"Unknown future gradient mode: {gradient_mode}")


def parallel_forward(
    model: LookaheadTransformer,
    embeddings: Tensor,
    plan: AttentionPlan,
    losses: PassLosses | None,
    *,
    output_intermediate_states: bool,
    evaluation_diagnostics: bool = False,
    active_passes: int | None = None,
    reference_loss_counts: tuple[int, int] | None = None,
) -> LookaheadOutput:
    """Run all positions on every pass; reuse metadata, never reuse a prior pass bank."""
    policy = model.lookahead_config
    num_passes = policy.num_passes if active_passes is None else active_passes
    if type(num_passes) is not int or not 1 <= num_passes <= policy.num_passes:
        raise ValueError("active_passes must be between 1 and the configured maximum")
    if losses is not None and losses.num_passes != num_passes:
        raise ValueError("loss pass count must match active_passes")
    snapshots: list[PassOutput] = []
    auxiliary_pass_indices: list[int] = []
    auxiliary_pass_weights: list[float] = []
    fbw_weights = feedback_pass_weights(num_passes, policy.feedback_loss_weight)
    draft_means: list[Tensor] = []
    future_means: list[Tensor] = []
    draft_contribution = future_contribution = None
    hidden = embeddings
    feedback_states = embeddings
    for pass_index in range(num_passes):
        with record_function(f"lookahead/pass_{pass_index + 1}"):
            inputs = (
                embeddings
                if pass_index == 0
                else feedback_inputs(model, embeddings, feedback_states, plan.metadata, pass_index + 1)
            )
            trace = {} if evaluation_diagnostics and pass_index == num_passes - 1 else None
            supervise_auxiliary = (
                model.training and losses is not None
                and (policy.auxiliary_loss_passes == "all" or pass_index == num_passes - 1)
            )
            pass_kwargs = {} if trace is None else {"trace": trace}
            if supervise_auxiliary and policy.draft_loss_weight:
                pass_kwargs["reuse_draft_logits"] = True
            with gate_scope("real_pseudo", pass_index + 1, plan.metadata.valid):
                result = model.sequence_pass(inputs, plan, **pass_kwargs)
            hidden = result.hidden_states
            feedback_states = model.pack_feedback_states(hidden, result.pseudo_states)
            if output_intermediate_states:
                snapshots.append(result)
            # No intermediate vocabulary projection when no loss is requested.
            if losses is not None or pass_index == num_passes - 1:
                with record_function("lookahead/head_and_loss"):
                    logits = model.get_output_embeddings()(hidden)
                    if losses is not None:
                        slot_weight = model.lookahead_config.refined_future_loss_weight
                        if slot_weight:
                            if result.refined_pseudo_states is None:
                                raise RuntimeError("R1 final-pair objective requires final second-slot states")
                            losses.add(
                                logits,
                                refined_future_logits=model.get_output_embeddings()(result.refined_pseudo_states),
                                metadata=plan.metadata, refined_future_weight=slot_weight,
                                reference_loss_counts=reference_loss_counts,
                            )
                        else:
                            losses.add(logits)
            if supervise_auxiliary and (policy.draft_loss_weight or policy.future_loss_weight):
                auxiliary_pass_indices.append(pass_index + 1)
                pass_weight = (fbw_weights[pass_index]
                               if policy.auxiliary_loss_passes == "all"
                               and policy.auxiliary_loss_weighting == "fbw" else 1.0)
                auxiliary_pass_weights.append(pass_weight)
                if policy.future_loss_weight:
                    future_logits = project_future_states(
                        model.get_output_embeddings(), result.pseudo_states,
                        policy.future_gradient_mode,
                    )
                    ce, future_valid = future_token_terms(future_logits, losses.targets, plan.metadata)
                    future_count = future_valid.sum().clamp_min(1)
                    future_scale = losses.token_count / future_count
                    if reference_loss_counts is None:
                        future_means.append(ce.sum() / future_count)
                    else:
                        # Whole documents from one reference bin may now live on
                        # several ranks. Preserve that bin's auxiliary objective.
                        response_count, reference_future_count = reference_loss_counts
                        future_scale = response_count / max(reference_future_count, 1)
                        future_means.append(ce.sum() * future_scale / losses.token_count.clamp_min(1))
                    # Each pass has its own valid-future-token mean. Preserve
                    # that mean when the backend reduces against NTP tokens.
                    contribution = (policy.future_loss_weight * ce * losses.token_count / future_count
                                    if reference_loss_counts is None else
                                    policy.future_loss_weight * ce * future_scale)
                    contribution = contribution * pass_weight
                    contribution = contribution[:, :losses.targets.targets.shape[1]]
                    future_contribution = (contribution if future_contribution is None
                                           else future_contribution + contribution)
                if policy.draft_loss_weight:
                    draft_logits = (result.draft_logits if result.draft_logits is not None
                                    else model.get_output_embeddings()(result.tentative_states))
                    draft_ce, _ = losses.targets.terms(draft_logits, compute_z_loss=False)
                    draft_means.append(draft_ce.sum() / losses.token_count.clamp_min(1))
                    contribution = policy.draft_loss_weight * draft_ce * pass_weight
                    draft_contribution = (contribution if draft_contribution is None
                                          else draft_contribution + contribution)
    valid = plan.metadata.valid
    output = LookaheadOutput(
        logits=logits,
        hidden_states=hidden,
        passes=tuple(snapshots),
        auxiliary_rms=(result.correction_rms * valid).sum() / valid.sum().clamp_min(1),
        pseudo_backend={"triton": "flex_triton", "sdpa": "math", "sdpa_auto": "sdpa_dispatch"}[plan.pseudo_backend],
        auxiliary_pass_indices=tuple(auxiliary_pass_indices),
        auxiliary_pass_weights=tuple(auxiliary_pass_weights),
        draft_pass_losses=tuple(draft_means),
        future_pass_losses=tuple(future_means),
    )
    if future_means:
        output.future_loss = (future_means[0] if len(future_means) == 1
                              else sum(w * mean for w, mean in zip(auxiliary_pass_weights, future_means)))
        output.future_loss_per_token = future_contribution
    if draft_means:
        output.draft_loss = (draft_means[0] if len(draft_means) == 1
                             else sum(w * mean for w, mean in zip(auxiliary_pass_weights, draft_means)))
        output.draft_loss_per_token = draft_contribution
    if evaluation_diagnostics:
        from .diagnostics import local_diagnostics
        output.diagnostics = local_diagnostics(model, result, plan, losses.targets, trace)
    return output
