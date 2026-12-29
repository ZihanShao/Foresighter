"""R2: recursive latent insertion and final refinement by one shared HRM.

Algorithm 1 of arXiv:2603.20219, adapted to the HRM L/H recurrence. There is
one backbone instance, no pseudo adapter, feedback gate, fusion or refiner.
Each invocation recomputes the expanded context; inserted hidden states keep
their graph and are never replaced by vocabulary samples or detached caches.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
from torch import nn
from torch.profiler import record_function
from torch.utils.checkpoint import checkpoint

from hrm_text_tf.hf.lookahead_backbone import LookaheadHRMCycleBackbone
from hrm_text_tf.hf.model import aligned_targets, validate_resume
from lookahead_tf.hf.attention import attend
from lookahead_tf.hf.losses import NextTokenTargets, compiled_vocabulary_loss
from lookahead_tf.hf.state import LookaheadOutput, resolve_metadata


@dataclass(frozen=True)
class ExpandedLayout:
    """Permutation of interleaved visible/latent storage, with paper permissions.

    A visible query reads preceding visible tokens and thoughts strictly before
    it. A latent reads visibles through its root and its own complete thought.
    Distinct thoughts cannot directly attend to each other. RoPE positions are
    the positions in the conceptually interleaved, expanded document.
    """
    valid: torch.Tensor
    documents: torch.Tensor
    roots: torch.Tensor
    latent: torch.Tensor
    positions: torch.Tensor
    backend: str
    mask: object | None = None
    kind: str = "expanded_latent"
    split_pseudo: bool = False

    @property
    def metadata(self):
        # The common attention dispatcher only needs metadata.valid for its
        # batch-shape contract; permissions are owned by this expanded layout.
        return self

    @property
    def query_length(self):
        return self.valid.shape[1]

    @property
    def key_length(self):
        return self.query_length

    def mask_mod(self):
        valid, documents, roots, latent = self.valid, self.documents, self.roots, self.latent
        length = self.query_length

        def allowed(batch, head, query, key):
            q, k = query.clamp_max(length - 1), key.clamp_max(length - 1)
            q_latent, k_latent = latent[batch, q], latent[batch, k]
            q_root, k_root = roots[batch, q], roots[batch, k]
            visible_key = ~k_latent & (k_root <= q_root)
            latent_key = k_latent & torch.where(q_latent, k_root == q_root, k_root < q_root)
            return ((query < length) & (key < length) & valid[batch, q] & valid[batch, k]
                    & (documents[batch, q] == documents[batch, k]) & (visible_key | latent_key))

        return allowed

    def prepare(self):
        if self.backend == "triton":
            from torch.nn.attention.flex_attention import FlexKernelOptions, create_block_mask
            if self.valid.device.type != "cuda" or "BACKEND" not in FlexKernelOptions.__annotations__:
                raise RuntimeError("R2 sparse attention requires CUDA with explicit FlexAttention backend selection")
            mask = create_block_mask(self.mask_mod(), self.valid.shape[0], None,
                                     self.query_length, self.key_length,
                                     device=self.valid.device, _compile=True)
        else:
            if self.valid.device.type != "cpu":
                raise RuntimeError("R2 CUDA execution requires sparse triton attention")
            batch = torch.arange(self.valid.shape[0], device=self.valid.device)[:, None, None, None]
            query = torch.arange(self.query_length, device=self.valid.device)[None, None, :, None]
            key = torch.arange(self.key_length, device=self.valid.device)[None, None, None, :]
            mask = self.mask_mod()(batch, 0, query, key)
        return replace(self, mask=mask)


def thinking_roots(metadata, labels, positions, selection):
    """Reserve the first answer prediction; optionally select subsequent ones.

    Labels are used only for the prompt/answer boundary and position selection,
    never as model inputs. Explicit thinking_mask is the inference equivalent.
    """
    eligible = metadata.valid & labels.ne(-100)
    seen = torch.where(eligible, metadata.documents + 1, 0).cummax(1).values
    preceding = torch.cat((torch.zeros_like(seen[:, :1]), seen[:, :-1]), dim=1)
    first = eligible & ((metadata.documents + 1) > preceding)
    if selection == "first_response":
        return first
    count = eligible.long().cumsum(1)
    origin = torch.where(first, count - 1, 0).cummax(1).values
    return eligible & ((count - origin) <= positions)


def root_indices(selected):
    counts = selected.long().sum(1)
    # A masked dummy thought lets even empty FSDP ranks execute every call.
    width = max(1, int(counts.max().item()))
    slots = torch.arange(selected.shape[1], device=selected.device).expand_as(selected)
    roots = torch.where(selected, slots, selected.shape[1]).sort(1).values[:, :width]
    valid = torch.arange(width, device=selected.device)[None] < counts[:, None]
    return roots.clamp_max(selected.shape[1] - 1), valid


def expanded_layout(metadata, roots, root_valid, depth):
    batch, length = metadata.valid.shape
    count = roots.shape[1]
    device = roots.device
    visible_roots = torch.arange(length, device=device).expand(batch, -1)
    root_documents = metadata.documents.gather(1, roots)
    earlier = ((roots[:, :, None] < visible_roots[:, None, :]) & root_valid[:, :, None]
               & (root_documents[:, :, None] == metadata.documents[:, None, :]))
    visible_positions = metadata.positions + depth * earlier.sum(1)
    if depth:
        latent_roots = roots[:, :, None].expand(batch, count, depth).reshape(batch, -1)
        latent_valid = root_valid[:, :, None].expand(batch, count, depth).reshape(batch, -1)
        latent_documents = root_documents[:, :, None].expand(batch, count, depth).reshape(batch, -1)
        # Account for previous thoughts in the same document, then the local slot.
        root_positions = visible_positions.gather(1, roots)
        slots = torch.arange(1, depth + 1, device=device)
        latent_positions = (root_positions[:, :, None] + slots).reshape(batch, -1)
    else:
        latent_roots = roots[:, :0]
        latent_valid = root_valid[:, :0]
        latent_documents = root_documents[:, :0]
        latent_positions = roots[:, :0]
    return ExpandedLayout(
        valid=torch.cat((metadata.valid, latent_valid), 1),
        documents=torch.cat((metadata.documents, latent_documents), 1),
        roots=torch.cat((visible_roots, latent_roots), 1),
        latent=torch.cat((torch.zeros_like(metadata.valid), torch.ones_like(latent_valid)), 1),
        positions=torch.cat((visible_positions, latent_positions), 1),
        backend="triton" if device.type == "cuda" else "sdpa",
    ).prepare()


class SharedHRMBackbone(LookaheadHRMCycleBackbone):
    """The identical complete L/H recurrence for real, latent and final passes."""

    def forward(self, inputs, *, layout):
        high = self.prepare_inputs(inputs)
        low = self.zL_init.to(high.dtype).expand_as(high)
        kwargs = dict(position_ids=layout.positions, attention_mask=layout, segment_ids=None)

        def stack(state, start, end):
            for index in range(start, end):
                block = self.layers[index]
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    state, _ = checkpoint(block, state, use_reentrant=False, **kwargs)
                else:
                    state, _ = block(state, **kwargs)
            return self.norm(state)

        for _ in range(self.config.h_cycles):
            for _ in range(self.config.l_cycles):
                low = stack(low + high, 0, self.config.l_layers)
            high = stack(high + low, self.config.l_layers, len(self.layers))
        return high


def latent_targets(labels, metadata, roots, root_valid, horizon):
    """Slot j predicts aligned label at the (j-1)-th next valid real root."""
    length = labels.shape[1]
    slots = torch.arange(length, device=labels.device).expand_as(labels)
    following = torch.where(metadata.valid, slots, length).flip(1).cummin(1).values.flip(1)
    following = torch.cat((following[:, 1:], torch.full_like(following[:, :1], length)), 1)
    cursor, valid = roots, root_valid
    owner = metadata.documents.gather(1, roots)
    targets = []
    for _ in range(horizon):
        target = labels.gather(1, cursor)
        same_document = owner.eq(metadata.documents.gather(1, cursor))
        keep = valid & same_document & metadata.valid.gather(1, cursor)
        targets.append(target.masked_fill(~keep, -100))
        successor = following.gather(1, cursor)
        valid = keep & successor.lt(length)
        cursor = successor.clamp_max(length - 1)
    return torch.stack(targets, 2).flatten(1, 2)


class SharedHRMLookahead(nn.Module):
    """One registered backbone; all Tau+1 forwards call that exact instance."""

    def __init__(self, settings):
        super().__init__()
        self.config = replace(settings.model)
        self.lookahead_config = replace(settings.lookahead)
        policy = self.lookahead_config
        if policy.refiner_variant != "R2" or self.config.backbone_layout != "hrm_cycle":
            raise ValueError("SharedHRMLookahead requires HRM-cycle R2")
        if self.config.pseudo_low_source != "zL_init" or self.config.refiner_repeats != 1:
            raise ValueError("R2 starts every complete backbone call from its own fresh low state")
        if settings.pass_schedule is not None or settings.checkpointing_min_passes:
            raise ValueError("R2 supports K1 without outer pass scheduling")
        self.saved_config = settings.to_dict()
        self.backbone = SharedHRMBackbone(self.config)
        self.compile_vocabulary_loss = False
        self.checkpointing_min_passes = 0

    @property
    def refiner_execution_depth(self):
        return 0

    def get_input_embeddings(self):
        return self.backbone.get_input_embeddings()

    def get_output_embeddings(self):
        return self.backbone.get_output_embeddings()

    def transformer_layers(self):
        return list(self.backbone.layers)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def validate_checkpoint_config(self, saved):
        validate_resume(self.saved_config, saved)

    def inference_pipeline(self, *, full_bandwidth=False, cache_storage="immutable"):
        if full_bandwidth or cache_storage != "immutable":
            raise ValueError("R2 supports full-prefix K1 inference, without static KV or outer feedback")
        return R2Inference(self)

    def forward(self, input_ids, labels=None, *, attention_mask=None, position_ids=None,
                segment_ids=None, thinking_mask=None, active_passes=None,
                reference_loss_counts=None, causal_block_mask=None):
        if active_passes not in (None, 1):
            raise ValueError("R2 uses K1; Tau counts latent insertion steps, not outer passes")
        metadata = resolve_metadata(input_ids, attention_mask, position_ids, segment_ids)
        policy = self.lookahead_config
        if thinking_mask is None:
            if labels is None:
                raise ValueError("R2 without labels requires explicit thinking_mask or its inference pipeline")
            thinking_mask = thinking_roots(metadata, labels, policy.thinking_positions, policy.thinking_selection)
        if thinking_mask.shape != input_ids.shape or thinking_mask.device != input_ids.device:
            raise ValueError("thinking_mask must match input_ids shape and device")
        if (thinking_mask.bool() & ~metadata.valid).any():
            raise ValueError("thinking_mask cannot select padding")
        roots, root_valid = root_indices(thinking_mask.bool())
        batch, length = input_ids.shape
        embeddings = self.get_input_embeddings()(input_ids)
        latent_inputs = []
        for depth in range(policy.latent_horizon + 1):
            # Original embeddings and previously inserted latent inputs persist.
            # Only the newly generated last-slot output is appended each step.
            inputs = (embeddings if not depth else
                      torch.cat((embeddings, torch.stack(latent_inputs, 2).flatten(1, 2)), 1))
            layout = expanded_layout(metadata, roots, root_valid, depth)
            with record_function(f"lookahead/r2/shared_backbone_{depth}"):
                hidden = self.backbone(inputs, layout=layout)
            if depth < policy.latent_horizon:
                indices = (roots if not depth else length + torch.arange(
                    roots.shape[1], device=input_ids.device)[None] * depth + depth - 1)
                generated = hidden.gather(1, indices.expand(batch, -1)[..., None].expand(-1, -1, hidden.shape[-1]))
                latent_inputs.append(generated * root_valid[..., None])
        visible_hidden = hidden[:, :length]
        latent_hidden = hidden[:, length:].reshape(batch, roots.shape[1], policy.latent_horizon, -1)
        head = self.get_output_embeddings()
        visible_logits = head(visible_hidden)
        latent_logits = head(latent_hidden.flatten(1, 2))
        # Paper inference reads the FIRST refined latent at thinking roots.
        # Visible NTP supervision below remains on final visible states.
        rows, thoughts = root_valid.nonzero(as_tuple=True)
        selected = roots[rows, thoughts]
        readout_hidden = visible_hidden.clone()
        readout_hidden[rows, selected] = latent_hidden[rows, thoughts, 0]
        logits = visible_logits.clone()
        logits[rows, selected] = latent_logits.reshape(batch, roots.shape[1], policy.latent_horizon, -1)[rows, thoughts, 0]
        output = LookaheadOutput(logits=logits, hidden_states=readout_hidden,
                                 pseudo_backend=layout.backend)
        output.visible_logits = visible_logits
        if labels is not None:
            targets = aligned_targets(labels, metadata)
            future = latent_targets(labels, metadata, roots, root_valid, policy.latent_horizon)
            slot_targets = NextTokenTargets(future, future.ne(-100), future.shape)
            if self.compile_vocabulary_loss:
                operator = compiled_vocabulary_loss(dynamic=True)
                targets, slot_targets = replace(targets, loss_operator=operator), replace(slot_targets, loss_operator=operator)
            ce, _ = targets.terms(visible_logits, compute_z_loss=False)
            latent_ce, _ = slot_targets.terms(latent_logits, compute_z_loss=False)
            readout_ce, _ = targets.terms(logits, compute_z_loss=False)
            count = targets.valid.sum()
            latent_count = slot_targets.valid.sum()
            denominator = count.clamp_min(1)
            # Eq. 3.8: SUM visible CE + F * SUM final latent CE. Distributed
            # response-count normalization is performed by the usual wrapper;
            # no rank-local future-count rescaling is needed or applied.
            contribution = policy.refined_future_loss_weight * latent_ce.sum()
            output.token_count = count
            output.valid_targets = targets.valid
            output.ntp_loss = ce.sum() / denominator
            output.pass_losses = (output.ntp_loss,)
            output.pass_loss_per_token = (ce.detach(),)
            output.loss_sum = ce.sum() + contribution
            output.loss = output.loss_sum / denominator
            output.final_ce = readout_ce.sum() / denominator
            output.latent_loss_sum = latent_ce.sum()
            output.latent_token_count = latent_count
            output.latent_loss_contribution = contribution
            output.loss_per_token = ce + policy.refined_future_loss_weight * torch.zeros_like(ce).scatter_add(
                1, roots, latent_ce.reshape(batch, roots.shape[1], policy.latent_horizon).sum(2))
        return output


@dataclass(frozen=True)
class R2State:
    next_logits: torch.Tensor
    input_ids: torch.Tensor
    valid: torch.Tensor
    thinking_mask: torch.Tensor
    length: int
    owner: object


class R2Inference:
    """Recompute the full expanded prefix, preserving thought positions.

    No causal KV-cache shortcut is valid for a bidirectional latent thought.
    Regenerating old latent inputs is deterministic in eval and follows the same
    expanded-context procedure used in training. Prompt boundaries are explicit.
    """
    mode = "r2"

    def __init__(self, model):
        self.model = model

    def capabilities(self):
        return {"full_bandwidth": False, "policies": ("r2",), "outer_feedback": False,
                "immutable_cache": True, "cache_storage": "full_prefix", "right_padding": True}

    def _run(self, ids, valid, thoughts):
        if self.model.training:
            raise ValueError("R2 inference requires model.eval()")
        output = self.model(ids, attention_mask=valid, thinking_mask=thoughts)
        last = torch.where(valid, torch.arange(ids.shape[1], device=ids.device), -1).amax(1)
        logits = output.logits[torch.arange(ids.shape[0], device=ids.device), last].clone()
        return R2State(logits, ids, valid, thoughts, ids.shape[1], self)

    @torch.inference_mode()
    def prefill(self, prompt_ids, *, attention_mask=None):
        if prompt_ids.ndim != 2 or min(prompt_ids.shape) < 1:
            raise ValueError("R2 prefill requires nonempty [batch, sequence] IDs")
        valid = torch.ones_like(prompt_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if valid.shape != prompt_ids.shape or valid.device != prompt_ids.device:
            raise ValueError("R2 prompt mask must match token IDs")
        lengths = valid.long().sum(1)
        if (lengths < 1).any() or not torch.equal(valid, torch.arange(prompt_ids.shape[1], device=prompt_ids.device)[None] < lengths[:, None]):
            raise ValueError("R2 prefill supports nonempty right-padded prompts")
        if (lengths > self.model.config.max_position_embeddings).any():
            raise ValueError("R2 prompt exceeds visible context limit")
        thoughts = torch.zeros_like(valid)
        thoughts.scatter_(1, (lengths - 1)[:, None], True)
        return self._run(prompt_ids.clone(), valid.clone(), thoughts)

    @torch.inference_mode()
    def step(self, token_ids, state, *, attention_mask=None):
        if state.owner is not self:
            raise ValueError("R2 state belongs to a different pipeline")
        if token_ids.shape != (state.input_ids.shape[0], 1) or token_ids.device != state.input_ids.device:
            raise ValueError("R2 step consumes one real token per row on the original device")
        valid = torch.ones_like(token_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
        if valid.shape != token_ids.shape or valid.device != token_ids.device:
            raise ValueError("R2 step mask must match token IDs")
        if (valid[:, 0] & (state.valid.sum(1) >= self.model.config.max_position_embeddings)).any():
            raise ValueError("R2 continuation exceeds visible context limit")
        policy = self.model.lookahead_config
        next_thought = (valid & (state.thinking_mask.sum(1)[:, None] < policy.thinking_positions)
                        if policy.thinking_selection == "sequential" else torch.zeros_like(valid))
        return self._run(torch.cat((state.input_ids, token_ids), 1),
                         torch.cat((state.valid, valid), 1),
                         torch.cat((state.thinking_mask, next_thought), 1))

    def fork(self, state):
        if state.owner is not self:
            raise ValueError("R2 state belongs to a different pipeline")
        return replace(state)
