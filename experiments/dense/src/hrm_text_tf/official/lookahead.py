"""Configurable Lookahead architectures on the same official HRM recipe.

No MuonH settings are imported into training. The model keeps its weighted-pass
objective; the optimizer, LR, EMA, sampler and token normalization are upstream.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace

import torch
import torch.distributed as dist
from torch import nn

from hrm_text_tf.hf.config import ModelConfig
from hrm_text_tf.hf.lookahead import MatchedLookahead
from hrm_text_tf.hf.model import aligned_targets
from lookahead_tf.hf import training
from lookahead_tf.hf.attention import AttentionLayout, AttentionPlan
from lookahead_tf.hf.losses import PassLosses, compiled_vocabulary_loss
from lookahead_tf.hf.state import resolve_metadata
from lookahead_tf.policy import LookaheadConfig

from .config import LookaheadArchitecture, LookaheadLosses
from .pass_schedule import PassSchedule


@contextmanager
def shared_projection_weights(model, enabled):
    blocks = []
    try:
        if enabled:
            for block in model.transformer_layers():
                previous = getattr(block, "_packed_projection_weights", None)
                blocks.append((block, previous))
                block._packed_projection_weights = block.pack_projection_weights()
                for weight in block._packed_projection_weights:
                    torch._dynamo.mark_static(weight)
        yield
    finally:
        for block, previous in blocks:
            if previous is None:
                del block._packed_projection_weights
            else:
                block._packed_projection_weights = previous


@dataclass
class ModelSettings:
    model: ModelConfig
    lookahead: LookaheadConfig
    pass_schedule: PassSchedule | None = None
    schedule_seed: int = 0
    checkpointing_min_passes: int = 0

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class AllFlexPlan(AttentionPlan):
    # The official packer supplies a full-sequence causal mask for these same
    # documents and prefix-valid tokens. Reuse it for real and R0 self-refiner.
    causal_mask: object | None = field(default=None, repr=False, compare=False)
    split_pseudo_attention: bool = False

    def _repeat_batch(self, repeats):
        # The packer's BlockMask belongs to the original batch. Rebuild it from
        # repeated metadata, retaining all-Flex and split-pseudo execution.
        return replace(self, metadata=self.metadata.repeat_batch(repeats), causal_mask=None)

    def get(self, kind, window=None, *, block_first_to_second=False):
        key = kind, window, block_first_to_second
        if key not in self._layouts:
            if kind == "pseudo" and self.split_pseudo_attention and window is None:
                self._layouts[key] = replace(self.get("real"), kind="pseudo", split_pseudo=True)
                return self._layouts[key]
            if kind == "refiner":
                self._layouts[key] = replace(
                    self.get("real", window, block_first_to_second=block_first_to_second),
                    kind="refiner",
                )
                return self._layouts[key]
            backend = "triton" if self.metadata.valid.device.type == "cuda" else "sdpa"
            shared = (self.causal_mask if kind == "real" and window is None
                      and not block_first_to_second else None)
            self._layouts[key] = AttentionLayout(
                self.metadata,
                self.roots.repeat_interleave(2) if kind == "latent_refiner" else self.roots,
                kind,
                window,
                backend,
                mask=shared,
                block_first_to_second=block_first_to_second,
            ).prepare()
        return self._layouts[key]


class OfficialLookahead(MatchedLookahead):
    def __init__(self, config):
        super().__init__(config)
        self.compile_vocabulary_loss = False
        self.share_projection_weights = False
        self.split_pseudo_attention = False
        self.checkpointing_min_passes = config.checkpointing_min_passes
        if (self.checkpointing_min_passes
                and not 2 <= self.checkpointing_min_passes <= config.lookahead.num_passes):
            raise ValueError("checkpointing_min_passes must be between 2 and maximum K")

    def forward(self, input_ids, labels, *, attention_mask, position_ids, segment_ids,
                active_passes=None, reference_loss_counts=None, causal_block_mask=None):
        passes = self.lookahead_config.num_passes if active_passes is None else active_passes
        if self.checkpointing_min_passes:
            enabled = passes >= self.checkpointing_min_passes
            self.backbone.gradient_checkpointing = enabled
            self.lookahead_config = replace(self.lookahead_config, checkpoint_refiner=enabled)
        if self.share_projection_weights and (
                self.backbone.gradient_checkpointing or self.lookahead_config.checkpoint_refiner):
            raise ValueError("shared projection packing requires recomputation off")
        metadata = resolve_metadata(input_ids, attention_mask, position_ids, segment_ids)
        plan = AllFlexPlan(metadata, "triton" if input_ids.is_cuda else "sdpa",
                           causal_mask=causal_block_mask,
                           split_pseudo_attention=self.split_pseudo_attention)
        targets = aligned_targets(labels, metadata)
        if self.compile_vocabulary_loss:
            targets = replace(targets, loss_operator=compiled_vocabulary_loss(
                dynamic=getattr(self, "compile_dynamic_packs", False)))
        losses = PassLosses(
            targets,
            passes,
            self.lookahead_config.feedback_loss_weight,
            0.0,
        )
        with shared_projection_weights(self, self.share_projection_weights):
            output = training.parallel_forward(
                self,
                self.get_input_embeddings()(input_ids),
                plan,
                losses,
                output_intermediate_states=False,
                active_passes=passes,
                reference_loss_counts=reference_loss_counts,
            )
        losses.attach(output)
        # Normalize the whole objective, including the selected D/P aggregate, so
        # their weight relative to primary CE matches the referenced recipe.
        normalizer = 1 + self.lookahead_config.feedback_loss_weight if passes > 1 else 1.0
        output.loss_sum = output.loss_sum / normalizer
        output.loss = output.loss / normalizer
        output.ntp_loss = output.ntp_loss / normalizer
        output.final_ce = output.pass_losses[-1]
        return output


class LookaheadLM(nn.Module):
    def __init__(self, settings):
        super().__init__()
        if settings.lookahead.refiner_variant == "R2":
            from .r2 import SharedHRMLookahead
            self.core = SharedHRMLookahead(settings)
        else:
            self.core = OfficialLookahead(settings)
        self.pass_schedule = settings.pass_schedule
        self.schedule_seed = settings.schedule_seed
        self.pinned_schedule = None

    def pin_training_horizon(self, total_steps):
        if self.pass_schedule is not None:
            pinned = self.pass_schedule.pin(total_steps, self.schedule_seed)
            if self.pinned_schedule is not None and pinned != self.pinned_schedule:
                raise ValueError("cannot change the pinned pass schedule horizon")
            self.pinned_schedule = pinned

    def schedule_receipt(self):
        return None if self.pinned_schedule is None else self.pinned_schedule.receipt()

    def compute_train_extra_args(self, train_state):
        passes, stage = self.core.lookahead_config.num_passes, 0
        if self.pass_schedule is not None:
            if self.pinned_schedule is None or train_state.total_steps != self.pinned_schedule.total_steps:
                raise ValueError("pin the unchanged training horizon before selecting passes")
            passes, stage = self.pinned_schedule.select(train_state.step - 1)
        checkpointing = (passes >= self.core.checkpointing_min_passes
                         if self.core.checkpointing_min_passes
                         else self.core.backbone.gradient_checkpointing)
        policy = self.core.lookahead_config
        if policy.refiner_variant == "R2":
            return {"active_passes": 1, "pass_stage": 0,
                    "activation_checkpointing": checkpointing,
                    "forward_blocks": (policy.latent_horizon + 1) * self.core.config.backbone_forward_blocks}
        pseudo_branches = policy.pseudo_top_k if policy.pseudo_candidate_mode == "independent" else 1
        return {"active_passes": passes, "pass_stage": stage,
                "activation_checkpointing": checkpointing,
                "forward_blocks": passes * ((1 + pseudo_branches) * self.core.config.backbone_forward_blocks
                                            + self.core.refiner_execution_depth)}

    def forward(self, carry, batch, *, active_passes=None, global_response_tokens=None, **unused):
        if self.training and self.pass_schedule is not None and active_passes is None:
            raise ValueError("scheduled training requires active_passes from the training step")
        ids = batch["inputs"].long().unsqueeze(0)
        labels = batch["labels"].long().unsqueeze(0)
        total = int(batch["total_seqlen"].value)
        mask = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0) < total
        reference_counts = (None if "reference_replicas" not in batch else
                            (int(batch["reference_response_tokens"].value),
                             int(batch["reference_future_tokens"].value)))
        output = self.core(
            ids,
            labels,
            attention_mask=mask,
            position_ids=batch["position_ids"].long().unsqueeze(0),
            segment_ids=batch["documents"].long().unsqueeze(0),
            active_passes=active_passes,
            reference_loss_counts=reference_counts,
            causal_block_mask=batch.get("block_mask"),
        )
        count = (labels != -100).sum()
        if global_response_tokens is not None:
            replicas = (int(batch["reference_replicas"].value)
                        if reference_counts is not None else dist.get_world_size())
            divisor = global_response_tokens.float() / replicas
        else:
            divisor = count.float()
            dist.all_reduce(divisor, op=dist.ReduceOp.AVG)
            if reference_counts is not None:
                # FSDP SUMs gradients; preserve the reference replica divisor.
                divisor *= dist.get_world_size() / int(batch["reference_replicas"].value)
        with torch.no_grad():
            valid = labels != -100
            correct = output.logits.argmax(-1).eq(labels) & valid
            # Match HRM's teacher-forced exact accuracy: every supervised
            # response token (including EOS) must be correct within an example.
            # Packed document IDs mark examples; exclude padding and examples
            # without supervised labels from the sequence denominator.
            documents, sequence_ids = torch.unique_consecutive(
                batch["documents"][:total], return_inverse=True,
            )
            sequence_counts = torch.zeros(
                (2, documents.numel()), dtype=torch.int64, device=labels.device,
            )
            sequence_counts.scatter_add_(
                1, sequence_ids.expand(2, -1),
                torch.stack((valid[0, :total], correct[0, :total])).long(),
            )
            supervised, matched = sequence_counts
            sequence_valid = supervised > 0
            metrics = {
                "loss": (output.loss_sum.detach(), count),
                "final_loss": (output.final_ce.detach() * count, count),
                "accuracy": (correct.sum(), count),
                "exact_accuracy": (
                    ((matched == supervised) & sequence_valid).sum(),
                    sequence_valid.sum(),
                ),
            }
            metrics.update({f"pass_{i + 1}_loss": (loss.detach() * count, count)
                            for i, loss in enumerate(output.pass_losses)})
            normalizer = (1 + self.core.lookahead_config.feedback_loss_weight
                          if len(output.pass_losses) > 1 else 1.0)
            refined = getattr(output, "refined_future_loss", None)
            if output.draft_loss is not None or output.future_loss is not None or refined is not None:
                metrics["ntp_loss"] = (output.ntp_loss.detach() * count, count)
            for name in ("draft", "future"):
                value = getattr(output, f"{name}_loss")
                if value is not None:
                    # Same response-count reduction as the training objective.
                    # Future CE is a local valid-future-target mean before this
                    # reduction; contribution metrics sum with ntp_loss to loss.
                    metrics[f"{name}_loss"] = (value.detach() * count, count)
                    contribution = getattr(output, f"{name}_loss_per_token")
                    metrics[f"{name}_loss_contribution"] = (
                        contribution.detach().sum() / normalizer, count,
                    )
            if refined is not None:
                metrics["refined_future_loss"] = (refined.detach() * count / normalizer, count)
                metrics["refined_future_loss_contribution"] = (
                    output.refined_future_loss_per_token.detach().sum() / normalizer, count,
                )
            if getattr(output, "latent_loss_sum", None) is not None:
                metrics["ntp_loss"] = (output.ntp_loss.detach() * count, count)
                metrics["latent_loss"] = (output.latent_loss_sum.detach(), output.latent_token_count)
                metrics["latent_loss_contribution"] = (output.latent_loss_contribution.detach(), count)
        return None, output.loss_sum / divisor, metrics


def model_settings(shape, *, vocab_size=65536, checkpointing=False, pass_schedule=None,
                   schedule_seed=0, losses=None, checkpointing_min_passes=0):
    if shape.pseudo_candidate_mode == "independent" and shape.pseudo_top_k > vocab_size:
        raise ValueError("independent pseudo_top_k must not exceed the active vocabulary size")
    losses = losses or LookaheadLosses()
    return ModelSettings(
        ModelConfig(
            hidden_size=shape.hidden_size,
            intermediate_size=shape.intermediate_size,
            num_attention_heads=shape.num_attention_heads,
            num_key_value_heads=shape.num_attention_heads,
            num_hidden_layers=shape.num_hidden_layers,
            backbone_layout=shape.backbone_layout,
            pseudo_low_source=shape.pseudo_low_source,
            l_layers=shape.l_layers,
            l_cycles=shape.l_cycles,
            h_layers=shape.h_layers,
            h_cycles=shape.h_cycles,
            refiner_repeats=shape.refiner_repeats,
            vocab_size=vocab_size,
            max_position_embeddings=4096,
            initializer_range=shape.hidden_size ** -0.5,
            gradient_checkpointing=checkpointing,
        ),
        LookaheadConfig(
            num_passes=shape.num_passes,
            feedback_source=shape.feedback_source,
            pseudo_initializer="A3" if shape.refiner_variant == "R2" else "A2",
            pseudo_top_k=shape.pseudo_top_k,
            pseudo_candidate_mode=shape.pseudo_candidate_mode,
            refiner_variant=shape.refiner_variant,
            latent_horizon=shape.latent_horizon,
            thinking_positions=shape.thinking_positions,
            thinking_selection=shape.thinking_selection,
            refiner_gate_bias=shape.refiner_gate_bias,
            refiner_memory=shape.refiner_memory,
            refiner_memory_only=shape.refiner_memory_only,
            cache_layer_indices=shape.cache_layer_indices,
            num_refiner_layers=shape.num_refiner_layers,
            refiner_activation="swiglu",
            attention_backend="triton",
            checkpoint_refiner=checkpointing,
            draft_loss_weight=losses.draft_loss_weight,
            future_loss_weight=losses.future_loss_weight,
            auxiliary_loss_passes=losses.auxiliary_loss_passes,
            auxiliary_loss_weighting=losses.auxiliary_loss_weighting,
            future_gradient_mode="all",
            refined_future_loss_weight=losses.refined_future_loss_weight,
        ),
        pass_schedule,
        schedule_seed,
        checkpointing_min_passes,
    )


def install_builder(official, args, shape=None, pass_schedule=None, losses=None):
    shape = shape or LookaheadArchitecture()
    if shape.refiner_variant == "R2" and (
        getattr(args, "split_pseudo_attention", False) or getattr(args, "compile_a2_mix", False)
        or getattr(args, "batch_pseudo_candidates", False)
    ):
        raise ValueError("R2 direct expanded-context passes do not use pseudo execution optimizations")
    if getattr(args, "batch_pseudo_candidates", False) and shape.pseudo_candidate_mode != "independent":
        raise ValueError("batch-pseudo-candidates requires independent pseudo candidates")
    fsdp_grouping = getattr(args, "lookahead_fsdp_grouping", "block")
    if fsdp_grouping not in ("block", "model"):
        raise ValueError("Lookahead FSDP grouping must be block or model")

    def create_model_and_carry(config, metadata, local_batch_size):
        settings = model_settings(
            shape, vocab_size=metadata.vocab_size, checkpointing=args.checkpointing,
            pass_schedule=pass_schedule, schedule_seed=config.seed,
            losses=losses,
            checkpointing_min_passes=getattr(args, "checkpointing_min_passes", 0),
        )
        with torch.device("cuda"):
            model = LookaheadLM(settings)
        model.core.compile_vocabulary_loss = getattr(args, "compile_vocabulary_loss", False)
        model.core.split_pseudo_attention = getattr(args, "split_pseudo_attention", False)
        model.core.compile_a2_mix = getattr(args, "compile_a2_mix", False)
        model.core.batch_pseudo_candidates = getattr(args, "batch_pseudo_candidates", False)
        layout = getattr(args, "reference_layout", None)
        variable_packs = layout is not None and layout.expansion > 1
        model.core.compile_dynamic_packs = variable_packs
        share_weights = getattr(args, "share_projection_weights", False)
        if share_weights and (
                fsdp_grouping != "model" or args.checkpointing
                or getattr(args, "checkpointing_min_passes", 0)
                or not isinstance(model.core, OfficialLookahead)):
            raise ValueError("shared projection packing requires model FSDP, R0/R1 and recomputation off")
        model.core.share_projection_weights = share_weights
        compile_stacks = getattr(args, "compile_hrm_stacks", False)
        if compile_stacks:
            if (fsdp_grouping != "model" or args.checkpointing
                    or getattr(args, "checkpointing_min_passes", 0)
                    or shape.backbone_layout != "hrm_cycle"
                    or not hasattr(model.core.backbone, "compile_stacks")):
                raise ValueError("compiled HRM stacks require hrm_cycle, model FSDP and recomputation off")
            model.core.backbone.compile_stacks(dynamic=variable_packs)
        if layout is not None and not args.resume_from:
            from .redistribution import reconstruct_reference_initialization

            reconstruct_reference_initialization(model, layout, dist.get_rank())
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
        for block in model.core.transformer_layers():
            if args.compile_blocks and not (
                    compile_stacks and any(block is layer for layer in model.core.backbone.layers)):
                # Redistribution varies local pack lengths even for R0/R1.
                # Keep lengths symbolic instead of exhausting the graph cache.
                block.compile(dynamic=shape.refiner_variant == "R2" or variable_packs)
            # Model grouping avoids repeated FSDP hooks on shared H/L blocks.
            # Keep compilation, parameters and upstream reduction policy intact.
            if fsdp_grouping == "block":
                official.apply_fsdp(block, torch.bfloat16)
        official.apply_fsdp(model, torch.bfloat16)
        optimizer = official.AdamATan2(
            model.parameters(),
            lr=torch.tensor(0.0, device="cpu"),
            betas=(config.beta1, config.beta2),
            weight_decay=config.weight_decay,
            ema=config.ema,
        )
        return model, None, optimizer

    official.create_model_and_carry = create_model_and_carry
