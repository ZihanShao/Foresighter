"""Parallel Look-ahead training policy; decoding has a separate inference API."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import pairwise

TRAINING_MODES = ("parallel", "vanilla")


def feedback_pass_weights(num_passes: int, feedback_weight: float) -> tuple[float, ...]:
    """Unnormalized primary FBW weights; callers may normalize by their sum."""
    return (1.0,) + (feedback_weight / (num_passes - 1),) * (num_passes - 1) if num_passes > 1 else (1.0,)


def validate_mode(mode: str) -> str:
    if mode == "end_to_end":
        raise ValueError(
            "end_to_end selected retired exact training; migrate explicitly to "
            "mode=parallel with num_passes and feedback_loss_weight"
        )
    if mode not in TRAINING_MODES:
        raise ValueError(f"mode must be one of {TRAINING_MODES}, got {mode!r}")
    return mode


@dataclass
class LookaheadConfig:
    mode: str = "parallel"
    num_passes: int = 2
    feedback_loss_weight: float = 1.0
    attention_backend: str = "triton"
    checkpoint_refiner: bool = False
    # Zero-based external bank selection; unused by self-only refiners.
    cache_layer_indices: tuple[int, ...] | None = None
    num_refiner_layers: int = 3
    refiner_activation: str = "swiglu"
    refiner_intermediate_size: int | None = None
    refiner_gate_bias: float = -2.0
    # Optional training-only final-pass pseudo prediction of x[t+2], using the
    # existing vocabulary head. No additional parameters or future inputs.
    future_loss_weight: float = 0.0
    # Parameter-preserving mechanism controls; forward values stay identical.
    future_gradient_mode: str = "all"

    # D0=0 / D1=.05 in the focused study; arbitrary nonnegative beta is explicit.
    draft_loss_weight: float = 0.0
    # D/P supervise the last outer pass by default. All-pass reduction is
    # explicit so old sum-based checkpoints cannot silently change objectives.
    auxiliary_loss_passes: str = "final"
    auxiliary_loss_weighting: str = "sum"
    # R1 final second-slot CE in every outer pass; independent of FBW weights.
    refined_future_loss_weight: float = 0.0
    pseudo_initializer: str = "A0"
    # A2 either mixes token embeddings before one pseudo traversal, or runs
    # each selected token independently and mixes the resulting latents.
    pseudo_candidate_mode: str = "soft_embedding"
    pseudo_top_k: int = 128
    pseudo_temperature: float = 1.0
    # Shared pre-gate embedding RMSNorm: ordinary feedback and A2 pseudo input.
    # The backbone's existing input normalization remains unchanged.
    normalize_feedback_embedding: bool = False
    # Independently normalize the gated product before the backbone's norm_emb.
    normalize_feedback_output: bool = False
    # Outer temporal carry only; A2 keeps its single-real-state input gate.
    feedback_source: str = "refined"
    refiner_variant: str = "R0"
    # R2 recursively inserts hidden-state latents and reuses the full backbone.
    # Tau is independent of outer K. No additional refiner parameters exist.
    latent_horizon: int = 2
    thinking_positions: int = 1
    thinking_selection: str = "first_response"
    # R0: a second, independently normalized causal attention branch in all
    # three blocks, with K/V projected from each block's evolving input states.
    refiner_memory: bool = False
    # With memory enabled, replace the real-bank read by ungated self-attention.
    refiner_memory_only: bool = False
    allow_objective_change_on_resume: bool = False

    def __post_init__(self) -> None:
        validate_mode(self.mode)
        if self.feedback_source not in {"refined", "refined_pseudo"}:
            raise ValueError("feedback_source must be refined or refined_pseudo")
        if self.feedback_source == "refined_pseudo" and (
            self.mode != "parallel" or self.refiner_variant == "R2"
        ):
            raise ValueError("refined_pseudo feedback requires parallel R0 or R1")
        if self.auxiliary_loss_passes not in {"final", "all"}:
            raise ValueError("auxiliary_loss_passes must be final or all")
        if self.auxiliary_loss_weighting not in {"sum", "fbw"}:
            raise ValueError("auxiliary_loss_weighting must be sum or fbw")
        minimum_refiners = 0 if self.refiner_variant == "R2" else 1
        if type(self.num_refiner_layers) is not int or self.num_refiner_layers < minimum_refiners:
            raise ValueError("num_refiner_layers must be a positive integer")
        if self.refiner_activation not in {"swiglu", "squared_relu"}:
            raise ValueError("refiner_activation must be swiglu or squared_relu")
        if type(self.num_passes) is not int or self.num_passes < 1:
            raise ValueError("num_passes must be a positive integer including the seed")
        if not math.isfinite(self.feedback_loss_weight) or self.feedback_loss_weight < 0:
            raise ValueError("feedback_loss_weight must be finite and nonnegative")
        if self.attention_backend not in ("triton", "sdpa", "sdpa_auto"):
            raise ValueError("attention_backend must be triton, sdpa or sdpa_auto")
        if type(self.allow_objective_change_on_resume) is not bool:
            raise ValueError("allow_objective_change_on_resume must be boolean")
        if type(self.checkpoint_refiner) is not bool:
            raise ValueError("checkpoint_refiner must be boolean")
        if type(self.normalize_feedback_embedding) is not bool:
            raise ValueError("normalize_feedback_embedding must be boolean")
        if type(self.normalize_feedback_output) is not bool:
            raise ValueError("normalize_feedback_output must be boolean")
        if self.pseudo_initializer not in ("A0", "A1", "A2", "A3"):
            raise ValueError("pseudo_initializer must be A0, A1, A2 or A3")
        if (self.pseudo_initializer == "A3") != (self.refiner_variant == "R2"):
            raise ValueError("A3 direct hidden-state insertion requires R2, and R2 requires A3")
        if self.pseudo_candidate_mode not in {"soft_embedding", "independent"}:
            raise ValueError("pseudo_candidate_mode must be soft_embedding or independent")
        if self.pseudo_candidate_mode == "independent" and self.pseudo_initializer != "A2":
            raise ValueError("independent pseudo candidates require the A2 initializer")
        if self.refiner_variant not in ("R0", "R1", "R2"):
            raise ValueError("refiner_variant must be R0, R1 or R2")
        if any(type(v) is not int or v < 1 for v in (self.latent_horizon, self.thinking_positions)):
            raise ValueError("latent_horizon and thinking_positions must be positive integers")
        if self.thinking_selection not in {"first_response", "sequential"}:
            raise ValueError("thinking_selection must be first_response or sequential")
        if self.refiner_variant == "R2":
            if (self.mode != "parallel" or self.num_passes != 1 or self.num_refiner_layers != 0
                    or self.refiner_memory or self.refiner_memory_only
                    or self.cache_layer_indices is not None
                    or self.pseudo_candidate_mode != "soft_embedding"
                    or self.normalize_feedback_embedding or self.normalize_feedback_output):
                raise ValueError("R2 requires parallel K1, zero separate refiners/memory, and direct latents")
            if self.draft_loss_weight or self.future_loss_weight or self.future_gradient_mode != "all":
                raise ValueError("R2 uses final expanded-context latent supervision (F), with D=P=0")
            if self.thinking_selection == "first_response" and self.thinking_positions != 1:
                raise ValueError("first_response requires thinking_positions=1; use sequential for n>1")
        if type(self.refiner_memory) is not bool:
            raise ValueError("refiner_memory must be boolean")
        if type(self.refiner_memory_only) is not bool:
            raise ValueError("refiner_memory_only must be boolean")
        if self.refiner_memory_only and not self.refiner_memory:
            raise ValueError("refiner_memory_only requires refiner_memory")
        if self.refiner_memory and self.refiner_variant != "R0":
            raise ValueError("refiner_memory requires R0")
        if type(self.pseudo_top_k) is not int or self.pseudo_top_k < 1:
            raise ValueError("pseudo_top_k must be a positive integer")
        if not math.isfinite(self.pseudo_temperature) or self.pseudo_temperature <= 0:
            raise ValueError("pseudo_temperature must be finite and positive")
        if not math.isfinite(self.draft_loss_weight) or self.draft_loss_weight < 0:
            raise ValueError("draft_loss_weight must be finite and nonnegative")
        if self.cache_layer_indices is not None:
            self.cache_layer_indices = tuple(self.cache_layer_indices)
            indices = self.cache_layer_indices
            if len(indices) != self.num_refiner_layers or any(type(i) is not int or i < 0 for i in indices):
                raise ValueError("cache_layer_indices must contain one nonnegative index per refiner")
            if any(a >= b for a, b in pairwise(indices)):
                raise ValueError("cache_layer_indices must be strictly increasing")
        if self.refiner_intermediate_size is not None and (type(self.refiner_intermediate_size) is not int or self.refiner_intermediate_size < 1):
            raise ValueError("refiner_intermediate_size must be positive")
        if not math.isfinite(self.refiner_gate_bias):
            raise ValueError("refiner_gate_bias must be finite")
        if not math.isfinite(self.future_loss_weight) or self.future_loss_weight < 0:
            raise ValueError("future_loss_weight must be finite and nonnegative")
        if self.future_gradient_mode not in {"all", "head_only", "states_only"}:
            raise ValueError("future_gradient_mode must be all, head_only or states_only")

        if not math.isfinite(self.refined_future_loss_weight) or self.refined_future_loss_weight < 0:
            raise ValueError("refined_future_loss_weight must be finite and nonnegative")
        if self.refined_future_loss_weight:
            if self.refiner_variant not in {"R1", "R2"} or self.mode != "parallel":
                raise ValueError("refined_future_loss_weight requires parallel R1 or R2")
            if self.future_loss_weight or self.draft_loss_weight:
                raise ValueError("R1 final-pair objective requires draft_loss_weight=future_loss_weight=0")

    def cache_layers(self, num_layers: int) -> tuple[int, ...]:
        if self.refiner_variant == "R2":
            return ()
        if num_layers < 3:
            raise ValueError("Look-ahead requires at least three backbone layers")
        if self.refiner_memory_only:
            return ()
        count = self.num_refiner_layers
        if count > num_layers:
            raise ValueError("external-bank refiners cannot exceed backbone depth")
        default = ((num_layers - 1,) if count == 1 else
                   tuple(round(i * (num_layers - 1) / (count - 1)) for i in range(count)))
        # Retain the historical middle-bank choice, including odd half-indices.
        if count == 3:
            default = (0, num_layers // 2, num_layers - 1)
        indices = self.cache_layer_indices or default
        if indices[-1] >= num_layers:
            raise ValueError("cache_layer_indices exceed the backbone depth")
        return indices

    @property
    def pseudo_branches(self) -> int:
        return self.pseudo_top_k if self.pseudo_candidate_mode == "independent" else 1

    def compute_multiplier(self, num_layers: int) -> float:
        """Block-application proxy, not a measured FLOP or latency ratio."""
        if self.refiner_variant == "R2":
            return float(self.latent_horizon + 1)
        self.cache_layers(num_layers)
        refiner_work = self.num_refiner_layers * (2 if self.refiner_variant == "R1" else 1)
        return (1.0 if self.mode == "vanilla" else
                self.num_passes * (1.0 + self.pseudo_branches + refiner_work / num_layers))


def paper_parameter_counts(width, layers=20, padded_vocab=32064, refiner_ffn_size=None,
                           pseudo_initializer="A0", refiner_variant="R0",
                           normalize_feedback_embedding=False, normalize_feedback_output=False,
                           feedback_source="refined",
                           refiner_memory=False, refiner_memory_only=False,
                           num_refiner_layers=3, refiner_activation="swiglu",
                           backbone_ffn_size=None):
    if refiner_variant == "R2":
        raise ValueError("R2 currently uses the HRM shared-backbone adapter, not this paper-profile count")
    from loop_transformer_backbones.paper2604_21106.profile import parameter_counts

    counts = parameter_counts(width, layers, padded_vocab)
    if backbone_ffn_size is not None:
        delta = layers * 2 * width * (backbone_ffn_size - 4 * width)
        for key in ("non_embedding_matrix_formula", "non_embedding_paper_N", "total_trainable"):
            counts[key] += delta
    counts["backbone_total_trainable"] = counts["total_trainable"]
    # Feedback 2D², A0/A1 adapter D², fusion 3D²+3D; each refiner
    # owns Q/O and either two squared-ReLU or three SwiGLU FFN matrices.
    intermediate = refiner_ffn_size or backbone_ffn_size or 4 * width
    r = num_refiner_layers
    ffn_matrices = 2 if refiner_activation == "squared_relu" else 3
    extra = 6 * width**2 + 3 * width + r * (
        2 * width**2 + ffn_matrices * width * intermediate + 2 * width)
    LookaheadConfig(pseudo_initializer=pseudo_initializer, refiner_variant=refiner_variant,
                    num_refiner_layers=r, refiner_activation=refiner_activation,
                    refiner_memory=refiner_memory,
                    refiner_memory_only=refiner_memory_only,
                    normalize_feedback_embedding=normalize_feedback_embedding,
                    normalize_feedback_output=normalize_feedback_output,
                    feedback_source=feedback_source)
    pair_parameters = width**2 if feedback_source == "refined_pseudo" else 0
    extra += pair_parameters
    norm_parameters = width * (normalize_feedback_embedding + normalize_feedback_output)
    extra += norm_parameters
    if pseudo_initializer == "A1" and width % 2:
        raise ValueError("A1 requires an even hidden width")
    if pseudo_initializer == "A2":
        extra -= width**2  # Removed adapter; feedback and embeddings are shared.
    if refiner_variant == "R1":
        extra += (2 * r - 3) * width**2 - 3 * width  # Replace fusion with local K/V.
    if refiner_memory:
        extra += 2 * r * width**2 + (0 if refiner_memory_only else r)
    counts["lookahead_parameters"] = extra
    counts["feedback_parameters"] = 2 * width**2 + norm_parameters + pair_parameters
    counts["total_trainable"] += extra
    counts["total_parameters"] = counts["total_trainable"]
    return counts


def validate_paper_lookahead_args(args):
    from loop_transformer_backbones.paper2604_21106.validation import validate_backbone_args

    metadata = validate_backbone_args(args)
    policy = LookaheadConfig(
        mode=args.lookahead_mode, num_passes=args.lookahead_num_passes,
        feedback_loss_weight=args.lookahead_feedback_loss_weight,
        attention_backend=args.lookahead_attention_backend,
        checkpoint_refiner=args.lookahead_checkpoint_refiner,
        cache_layer_indices=args.lookahead_cache_layers,
        refiner_intermediate_size=args.lookahead_refiner_ffn_size,
        refiner_gate_bias=args.lookahead_refiner_gate_bias,
        future_loss_weight=getattr(args, "lookahead_future_loss_weight", 0.0),
        **ablation_kwargs_from_args(args),
    )
    metadata.update(
        execution_architecture="lookahead", objective="lookahead_parallel_next_token",
        lookahead_mode=policy.mode, train_passes=policy.num_passes if policy.mode == "parallel" else 1,
        feedback_loss_weight=policy.feedback_loss_weight,
        cache_layer_indices=list(policy.cache_layers(args.num_layers)),
        refiner_activation="silu_gated", pseudo_backend=policy.attention_backend,
        activation_checkpointing=args.lookahead_gradient_checkpointing,
        checkpoint_refiner=policy.checkpoint_refiner,
        compile_blocks=getattr(args, "lookahead_compile_blocks", False),
        a2_embedding_bag=getattr(args, "lookahead_a2_embedding_bag", False),
        compile_precision_casts=("preserve" if getattr(args, "lookahead_compile_blocks", False) else None),
        block_application_multiplier=policy.compute_multiplier(args.num_layers),
        parameter_counts=paper_parameter_counts(
            args.hidden_size, args.num_layers, refiner_ffn_size=policy.refiner_intermediate_size,
            padded_vocab=getattr(args, "padded_vocab_size", 32064) or 32064,
            pseudo_initializer=policy.pseudo_initializer, refiner_variant=policy.refiner_variant,
            normalize_feedback_embedding=policy.normalize_feedback_embedding,
            normalize_feedback_output=policy.normalize_feedback_output,
            feedback_source=policy.feedback_source,
            refiner_memory=policy.refiner_memory,
            refiner_memory_only=policy.refiner_memory_only,
        ),
        future_loss_weight=policy.future_loss_weight,
        **{name: getattr(policy, name) for name in ABLATION_DEFAULTS},
    )
    if policy.refined_future_loss_weight:
        metadata["objective"] = "lookahead_parallel_final_pair"
    if policy.mode == "vanilla":
        metadata["parameter_counts"]["total_trainable"] = metadata["parameter_counts"]["backbone_total_trainable"]
    args.backbone_metadata = metadata
    if hasattr(args, "training_recipe_metadata"):
        args.training_recipe_metadata["model"] = metadata
    return metadata


# Shared by native evaluation, CLI validation and Megatron construction. Keep old
# checkpoints readable by assigning historical defaults only to absent fields.
# In particular, missing checkpoint k remains 8; fresh configs/CLI/presets use 128.
ABLATION_DEFAULTS = {
    "future_gradient_mode": "all",
    "draft_loss_weight": 0.0,
    "auxiliary_loss_passes": "final",
    "auxiliary_loss_weighting": "sum",
    "refined_future_loss_weight": 0.0,
    "pseudo_initializer": "A0",
    "pseudo_candidate_mode": "soft_embedding",
    "pseudo_top_k": 8,
    "pseudo_temperature": 1.0,
    "normalize_feedback_embedding": False,
    "normalize_feedback_output": False,
    "feedback_source": "refined",
    "refiner_variant": "R0",
    "refiner_memory": False,
    "refiner_memory_only": False,
    "allow_objective_change_on_resume": False,
}


def ablation_kwargs_from_args(args):
    return {name: getattr(args, "lookahead_" + name, default)
            for name, default in ABLATION_DEFAULTS.items()}


def validate_architecture_resume(saved: LookaheadConfig, current: LookaheadConfig):
    """Objective changes (including D0 -> D1) require an explicit resume opt-in.

    Architecture changes need a separate transfer, never a native continuation.
    Tensor shapes validate FFN width; these checks cover shape-preserving behavior.
    """
    keys = ["pseudo_initializer", "pseudo_candidate_mode", "refiner_variant", "refiner_memory", "refiner_memory_only", "cache_layer_indices",
            "num_refiner_layers", "refiner_activation",
            "normalize_feedback_embedding", "normalize_feedback_output", "feedback_source"]
    if saved.pseudo_initializer == "A2" or current.pseudo_initializer == "A2":
        keys += ["pseudo_top_k", "pseudo_temperature"]
    if saved.refiner_variant == "R2" or current.refiner_variant == "R2":
        keys += ["latent_horizon", "thinking_positions", "thinking_selection"]
    differences = [key for key in keys if getattr(saved, key) != getattr(current, key)]
    if differences:
        raise ValueError("Look-ahead architecture changed on resume: " + ", ".join(differences)
                         + "; use explicit weight transfer into a new run")

    objective = ("draft_loss_weight", "future_loss_weight", "future_gradient_mode",
                 "num_passes", "feedback_loss_weight", "mode", "refined_future_loss_weight",
                 "auxiliary_loss_passes", "auxiliary_loss_weighting")
    changed = [key for key in objective if getattr(saved, key) != getattr(current, key)]
    if changed and not current.allow_objective_change_on_resume:
        raise ValueError("Look-ahead objective changed on resume: " + ", ".join(changed)
                         + "; set allow_objective_change_on_resume explicitly to acknowledge")
