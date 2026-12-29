"""Architecture selection over pinned production and small-search recipes."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from lookahead_tf.policy import LookaheadConfig

from .continuation import Continuation
from .gradient_clipping import validate_max_grad_norm
from .kv_reuse import CycleKVReuse
from .pass_schedule import PassSchedule
from .reference_options import ReferenceOptions

REVISION = "aaa948ea674fd84b7bc455c9cfb455ecfefdf914"
RECIPE = {
    "global_batch_size": 196608,
    "epochs": 4,
    "lr": 2.2e-4,
    "lr_min_ratio": 1.0,
    "lr_warmup_steps": 2000,
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "ema": 0.9999,
    "seed": 0,
    "fwd_bwd_dtype": "bfloat16",
}
RECIPE_PROFILES = {
    "official_recipe": RECIPE,
    # Preserve the warmup fraction when reducing the four-epoch horizon to one.
    "lookahead_search_1epoch": {**RECIPE, "epochs": 1, "lr_warmup_steps": 500},
    # Shared small HRM/Lookahead recipe; preserve warmup token exposure while
    # reducing batch size. This is a starting point, not an empirically tuned LR.
    "small_search_1epoch": {
        **RECIPE, "epochs": 1, "lr": 3.0e-4,
        "global_batch_size": 131072, "lr_warmup_steps": 750,
    },
}


@dataclass(frozen=True)
class HRMArchitecture:
    """Shared search backbone, expressed in the native upstream config terms."""

    hidden_size: int
    num_heads: int
    expansion: float
    h_layers: int
    l_layers: int
    h_cycles: int
    l_cycles: int

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key != "expansion" and (type(value) is not int or value < 1):
                raise ValueError(f"{key} must be a positive integer")
        if (type(self.expansion) not in (int, float)
                or not math.isfinite(self.expansion) or self.expansion <= 0):
            raise ValueError("expansion must be finite and positive")
        if self.hidden_size % self.num_heads or (self.hidden_size // self.num_heads) % 2:
            raise ValueError("HRM requires even-dimensional attention heads")
        if self.intermediate_size < 1:
            raise ValueError("HRM intermediate_size must be positive")

    @property
    def intermediate_size(self):
        # Pinned upstream TransformerConfig: GLU expansion rounded up to 256.
        return math.ceil(round(self.expansion * self.hidden_size * 2 / 3) / 256) * 256

    @property
    def full_bp_steps(self):
        return self.h_cycles * (self.l_cycles + 1)

    @property
    def forward_blocks(self):
        return self.h_cycles * (self.l_cycles * self.l_layers + self.h_layers)

    @property
    def parameter_count(self):
        d, f = self.hidden_size, self.intermediate_size
        return 2 * 65536 * d + (self.h_layers + self.l_layers) * (5 * d * d + 3 * d * f)


@dataclass(frozen=True)
class LookaheadArchitecture:
    hidden_size: int = 1536
    intermediate_size: int = 4096
    num_attention_heads: int = 12
    num_hidden_layers: int = 30
    num_passes: int = 2
    num_refiner_layers: int = 3
    backbone_layout: str = "sequential"
    # Pseudo branch low-state source: the stored zL_init buffer, or the real
    # branch's final low state at the same valid root.
    pseudo_low_source: str = "zL_init"
    l_layers: int = 15
    l_cycles: int = 3
    h_layers: int = 18
    h_cycles: int = 1
    refiner_repeats: int = 1
    refiner_variant: str = "R0"
    latent_horizon: int = 2
    thinking_positions: int = 1
    thinking_selection: str = "first_response"
    refiner_gate_bias: float = -2.0
    pseudo_candidate_mode: str = "soft_embedding"
    pseudo_top_k: int = 128
    feedback_source: str = "refined"
    # Historical HRM presets use self-only memory. External-bank R0 and R1 use both
    # flags false and indexes real KV by execution order (including L repeats).
    refiner_memory: bool = True
    refiner_memory_only: bool = True
    cache_layer_indices: tuple[int, ...] | None = None

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key in {"backbone_layout", "pseudo_low_source", "refiner_gate_bias",
                       "pseudo_candidate_mode", "refiner_memory", "refiner_memory_only",
                       "cache_layer_indices", "refiner_variant", "thinking_selection", "feedback_source"}:
                continue
            if key == "num_refiner_layers" and self.refiner_variant == "R2" and type(value) is int and value == 0:
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.refiner_gate_bias) not in (int, float) or not math.isfinite(self.refiner_gate_bias):
            raise ValueError("refiner_gate_bias must be finite")
        if self.backbone_layout not in {"sequential", "hrm_cycle"}:
            raise ValueError("backbone_layout must be sequential or hrm_cycle")
        if self.backbone_layout != "hrm_cycle" and (self.h_cycles != 1 or self.refiner_repeats != 1):
            raise ValueError("repeated H/refiner execution requires the hrm_cycle layout")
        if self.pseudo_low_source not in {"zL_init", "real_final"}:
            raise ValueError("pseudo_low_source must be zL_init or real_final")
        if self.pseudo_low_source == "real_final" and self.backbone_layout != "hrm_cycle":
            raise ValueError("pseudo_low_source=real_final requires the hrm_cycle layout")
        if self.pseudo_candidate_mode not in {"soft_embedding", "independent"}:
            raise ValueError("pseudo_candidate_mode must be soft_embedding or independent")
        if self.num_hidden_layers < 3:
            raise ValueError("Lookahead requires at least three layers")
        if (self.backbone_layout == "hrm_cycle"
                and self.num_hidden_layers != self.l_layers + self.h_layers):
            raise ValueError("hrm_cycle num_hidden_layers must equal l_layers + h_layers")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError("Lookahead requires even-dimensional attention heads")
        policy = LookaheadConfig(
            refiner_variant=self.refiner_variant,
            pseudo_initializer="A3" if self.refiner_variant == "R2" else "A2",
            num_passes=self.num_passes,
            feedback_source=self.feedback_source,
            latent_horizon=self.latent_horizon, thinking_positions=self.thinking_positions,
            thinking_selection=self.thinking_selection,
            refiner_memory=self.refiner_memory, refiner_memory_only=self.refiner_memory_only,
            num_refiner_layers=self.num_refiner_layers, cache_layer_indices=self.cache_layer_indices,
        )
        if self.refiner_variant == "R2" and (
            self.backbone_layout != "hrm_cycle" or self.pseudo_low_source != "zL_init"
            or self.refiner_repeats != 1 or self.pseudo_candidate_mode != "soft_embedding"
        ):
            raise ValueError("HRM R2 requires hrm_cycle, fresh zL_init per call and no separate refiner repeats")
        if self.refiner_memory and not self.refiner_memory_only:
            raise ValueError("HRM supports self-only or external-bank refiners, not dual memory")
        if self.refiner_memory_only and self.cache_layer_indices is not None:
            raise ValueError("cache_layer_indices require an external-bank refiner")
        policy.cache_layers(self.backbone_forward_blocks)
        object.__setattr__(self, "cache_layer_indices", policy.cache_layer_indices)

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @property
    def forward_blocks(self):
        if self.refiner_variant == "R2":
            return (self.latent_horizon + 1) * self.backbone_forward_blocks
        return self.num_passes * ((1 + self.pseudo_branches) * self.backbone_forward_blocks
                                 + self.num_refiner_layers * self.refiner_repeats)

    @property
    def pseudo_branches(self):
        return self.pseudo_top_k if self.pseudo_candidate_mode == "independent" else 1

    @property
    def backbone_forward_blocks(self):
        return (self.h_cycles * (self.l_cycles * self.l_layers + self.h_layers)
                if self.backbone_layout == "hrm_cycle" else self.num_hidden_layers)

    def parameter_count(self, vocab_size=65536):
        d, f = self.hidden_size, self.intermediate_size
        pair_parameters = d * d if self.feedback_source == "refined_pseudo" else 0
        block = 5 * d * d + 3 * d * f
        if self.refiner_variant == "R2":
            return 2 * vocab_size * d + self.num_hidden_layers * block
        if self.refiner_variant == "R1":
            # Full HRM blocks own local K/V; R1 has no 3*d*d+d fusion.
            return (2 * vocab_size * d
                    + (self.num_hidden_layers + self.num_refiner_layers) * block
                    + 2 * d * d + pair_parameters)
        return (2 * vocab_size * d
                + (self.num_hidden_layers + self.num_refiner_layers) * block + 5 * d * d + d
                - (0 if self.refiner_memory else 2 * self.num_refiner_layers * d * d)
                + pair_parameters)

    @property
    def pass_weights(self):
        # Preserve L1 + mean(L2..LK), normalized by 2; K3 is .5/.25/.25.
        if self.num_passes == 1:
            return [1.0]
        return [0.5] + [0.5 / (self.num_passes - 1)] * (self.num_passes - 1)


@dataclass(frozen=True)
class LookaheadLosses:
    """Configurable D/P pass supervision and per-pass R1 F, before normalization."""

    draft_loss_weight: float = 0.0
    future_loss_weight: float = 0.0
    refined_future_loss_weight: float = 0.0
    auxiliary_loss_passes: str = "final"
    auxiliary_loss_weighting: str = "sum"

    def __post_init__(self):
        for key, value in asdict(self).items():
            if key in {"auxiliary_loss_passes", "auxiliary_loss_weighting"}:
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        if self.auxiliary_loss_passes not in {"final", "all"}:
            raise ValueError("auxiliary_loss_passes must be final or all")
        if self.auxiliary_loss_weighting not in {"sum", "fbw"}:
            raise ValueError("auxiliary_loss_weighting must be sum or fbw")

    def receipt(self):
        return {
            **asdict(self),
            "future_gradient_mode": "all",
            **({"refined_future_loss_passes": "all",
                "refined_future_loss_weighting": "feedback_pass_weights"}
               if self.refined_future_loss_weight else {}),
            "normalization": ("divide primary + weighted D/P by 1 for K1, 2 for K>=2"
                              if not self.refined_future_loss_weight else
                              "divide primary + pass-weighted F by 1 for K1, 2 for K>=2"),
        }


@dataclass(frozen=True)
class HRMFeedback:
    num_passes: int = 3
    feedback_sources: tuple[str, ...] = ("H2",)

    def __post_init__(self):
        if type(self.num_passes) is not int or not 1 <= self.num_passes <= 3:
            raise ValueError("HRM FBW num_passes must be an integer from 1 to 3")
        order = ("L1", "L2", "L3", "H1", "L4", "L5", "L6", "H2")
        sources = self.feedback_sources
        if (not isinstance(sources, (tuple, list)) or not sources
                or any(not isinstance(s, str) or s not in order for s in sources)):
            raise ValueError("feedback_sources must be a nonempty list of H2/L3 cycle outputs")
        sources = tuple(sources)
        if (sources[-1] != "H2" or len(set(sources)) != len(sources)
                or tuple(sorted(sources, key=order.index)) != sources):
            raise ValueError("feedback_sources must be unique, in execution order, and include final H2")
        object.__setattr__(self, "feedback_sources", sources)

    def to_dict(self):
        # Preserve historical final-only receipts and checkpoint compatibility.
        result = {"num_passes": self.num_passes}
        if self.feedback_sources != ("H2",):
            result["feedback_sources"] = list(self.feedback_sources)
        return result

    @property
    def projection_parameters(self):
        return len(self.feedback_sources) * 1536 ** 2 if len(self.feedback_sources) > 1 else 0

    @property
    def parameter_count(self):
        # Native HRM plus the existing FBW gate (two projections and two RMSNorms).
        return 1213464576 + 2 * 1536 ** 2 + 2 * 1536 + self.projection_parameters


@dataclass(frozen=True)
class Experiment:
    arm: str = "hrm"
    lookahead: LookaheadArchitecture | None = None
    pass_schedule: PassSchedule | None = None
    losses: LookaheadLosses | None = None
    fbw: HRMFeedback | None = None
    continuation: Continuation | None = None
    max_grad_norm: float | None = None
    recipe_profile: str = "official_recipe"
    hrm: HRMArchitecture | None = None
    reference_validation: ReferenceOptions | None = None
    kv_reuse: CycleKVReuse | None = None

    @property
    def parameter_count(self):
        if self.fbw is not None:
            return self.fbw.parameter_count
        if self.hrm is not None:
            return self.hrm.parameter_count
        return 1213464576 if self.arm == "hrm" else self.lookahead.parameter_count()

    def receipt(self):
        if self.fbw is not None:
            k = self.fbw.num_passes
            return {
                "arm": self.arm, "fbw": self.fbw.to_dict(),
                "hrm": {"h_layers": 18, "l_layers": 15, "h_cycles": 2, "l_cycles": 3},
                "forward_blocks": 126 * k,
                "response_ce_weights": [1.0] if k == 1 else [0.5] + [0.5 / (k - 1)] * (k - 1),
                "pass_schedule": None if self.pass_schedule is None else self.pass_schedule.to_dict(),
                "feedback": "shifted previous-pass latent, normalized FBW gate, reset at document starts",
                "inner_bp": "K1: upstream warmup; K>1: preceding passes max(5, scheduled BP), final pass full BP8",
                **({"feedback_source_fusion": {
                    "operation": "concatenate_then_bias_free_linear",
                    "initialization": "final_H2_identity",
                    "states": "outputs of complete L/H stack invocations, including stack normalization",
                    "projection_parameters": self.fbw.projection_parameters,
                    "lm_head_source": "H2",
                }} if len(self.fbw.feedback_sources) > 1 else {}),
            }
        return {
            "arm": self.arm,
            **({"kv_reuse": self.kv_reuse.receipt()} if self.kv_reuse is not None else {}),
            **({"recipe_profile": self.recipe_profile}
               if self.recipe_profile != "official_recipe" else {}),
            "forward_blocks": (self.hrm.forward_blocks if self.hrm else 126)
            if self.arm == "hrm" else self.lookahead.forward_blocks,
            "hrm": (asdict(self.hrm) if self.hrm else
                    {"h_layers": 18, "l_layers": 15, "h_cycles": 2, "l_cycles": 3})
            if self.arm == "hrm" else None,
            "lookahead_shape": None if self.lookahead is None else asdict(self.lookahead),
            "response_ce_weights": [1.0] if self.arm == "hrm" else self.lookahead.pass_weights,
            "auxiliary_losses": (None if self.losses is None else {
                **self.losses.receipt(),
                **({"refined_future_loss_passes": "final_expanded_context",
                    "refined_future_loss_weighting": "all_latent_slots_sum",
                    "normalization": "visible CE sum + F * all latent CE sum, divided by response count"}
                   if self.lookahead is not None and self.lookahead.refiner_variant == "R2" else {}),
            }),
            **({"r2": {
                "method_reference": "arxiv:2603.20219v1 Algorithm 1, HRM backbone adaptation",
                "backbone_sharing": "one instance for every real/latent/final forward",
                "latent_initializer": "direct hidden-state insertion (A3)",
                "latent_horizon": self.lookahead.latent_horizon,
                "thinking_positions": self.lookahead.thinking_positions,
                "thinking_selection": self.lookahead.thinking_selection,
                "objective": "final visible CE sum + F * final all-latent CE sum, divided by response count",
                "readout": "first final latent at thinking roots, final visible state elsewhere",
                "separate_refiner_parameters": 0,
                "outer_feedback_parameters": 0,
            }} if self.lookahead is not None and self.lookahead.refiner_variant == "R2" else {}),
            "pass_schedule": None if self.pass_schedule is None else self.pass_schedule.to_dict(),
            "forward_blocks_convention": ("Tau+1 calls to the same complete HRM backbone; expanded tokens not FLOP-normalized"
                                          if self.lookahead is not None and self.lookahead.refiner_variant == "R2" else
                                          "maximum K; actual K and block calls logged each update"),
        }


def validate_experiment_receipt(saved, expected):
    """Retain exact resume contracts, admitting only historical defaults.

    Training adds further model/execution information to the architecture
    receipt, so compare the expected experiment fields as before.
    Older Lookahead shapes used one top-128 soft-embedding branch and self-only
    refiners. Never fill unrelated missing architecture settings.
    """
    if saved.get("recipe_profile", "official_recipe") != expected.get("recipe_profile", "official_recipe"):
        raise ValueError("resume architecture/objective differs: recipe_profile")
    if saved.get("kv_reuse") != expected.get("kv_reuse"):
        raise ValueError("resume architecture/objective differs: kv_reuse")
    for key, value in expected.items():
        previous = saved.get(key)
        if key == "lookahead_shape" and isinstance(previous, dict):
            previous = dict(previous)
            previous.setdefault("pseudo_candidate_mode", "soft_embedding")
            if previous["pseudo_candidate_mode"] == "soft_embedding":
                previous.setdefault("pseudo_top_k", 128)
            previous.setdefault("refiner_memory", True)
            previous.setdefault("refiner_memory_only", True)
            previous.setdefault("cache_layer_indices", None)
            previous.setdefault("h_cycles", 1)
            previous.setdefault("refiner_repeats", 1)
            previous.setdefault("refiner_variant", "R0")
            previous.setdefault("feedback_source", "refined")
            if previous["refiner_variant"] != "R2":
                previous.setdefault("latent_horizon", 2)
                previous.setdefault("thinking_positions", 1)
                previous.setdefault("thinking_selection", "first_response")
            value = dict(value)
            for shape in (previous, value):
                if shape.get("cache_layer_indices") is not None:
                    shape["cache_layer_indices"] = tuple(shape["cache_layer_indices"])
        if previous != value:
            raise ValueError(f"resume architecture/objective differs: {key}")


def _merge(base, override):
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = (_merge(result[key], value)
                       if isinstance(value, dict) and isinstance(result.get(key), dict)
                       else deepcopy(value))
    return result


def load_overrides(path, seen=()):
    """Resolve local inheritance, without importing a different training recipe."""
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("cyclic official config inheritance")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("official config must be a mapping")
    base = raw.pop("base", None)
    inherited = {} if base is None else load_overrides(path.parent / base, (*seen, path))
    return _merge(inherited, raw)


def split_experiment(overrides, arm=None):
    """Remove adapter settings before upstream Pydantic validation.

    Explicit --arm remains compatible with historical snapshots/configs. New
    configs select the arm themselves; a conflicting CLI selector is an error.
    """
    overrides = deepcopy(overrides)
    if {"model", "comparison", "optimizer", "schedule", "training"} & overrides.keys():
        raise ValueError("Use an official_recipe preset; the seed42/MuonH config is a different recipe")
    max_grad_norm = validate_max_grad_norm(overrides.pop("max_grad_norm", None))
    reference = overrides.pop("reference_validation", None)
    if reference is not None:
        reference = ReferenceOptions.from_dict(reference)
    continuation = overrides.pop("continuation", None)
    selection = overrides.pop("experiment", {})
    if not isinstance(selection, dict) or selection.keys() - {"arm", "lookahead", "pass_schedule", "losses", "fbw"}:
        raise ValueError("experiment accepts only arm, lookahead, pass_schedule, losses and fbw")
    selected_arm = selection.get("arm", arm or "hrm")
    if selected_arm not in {"hrm", "lookahead", "hrm_fbw"} or (arm and arm != selected_arm):
        raise ValueError("--arm conflicts with the configured experiment arm")
    recipe_profile = overrides.pop("recipe_profile", "official_recipe")
    if not isinstance(recipe_profile, str) or recipe_profile not in RECIPE_PROFILES:
        raise ValueError("unknown recipe_profile")
    if recipe_profile == "lookahead_search_1epoch" and selected_arm != "lookahead":
        raise ValueError("lookahead_search_1epoch requires the lookahead arm")
    if recipe_profile == "small_search_1epoch" and selected_arm not in {"hrm", "lookahead"}:
        raise ValueError("small_search_1epoch requires the hrm or lookahead arm")
    shared_shape = None
    if recipe_profile == "small_search_1epoch":
        arch = overrides.get("arch", {})
        try:
            shared_shape = HRMArchitecture(
                hidden_size=arch["hidden_size"], num_heads=arch["num_heads"],
                expansion=arch["expansion"], h_layers=arch["H_override"]["n_layers"],
                l_layers=arch["n_layers"], h_cycles=arch["H_cycles"], l_cycles=arch["L_cycles"],
            )
        except (KeyError, TypeError) as exc:
            raise ValueError("small search requires an explicit shared HRM backbone") from exc
    elif (recipe_profile == "official_recipe" and selected_arm == "hrm"
          and type(overrides.get("arch", {}).get("H_cycles")) is int
          and overrides["arch"]["H_cycles"] == 4):
        # Full-scale H4 keeps the pinned H18/L15 shape; only tied recurrence
        # changes. The scaffold and full-BP checks below still reject drift.
        shared_shape = HRMArchitecture(1536, 12, 4, 18, 15, 4, 3)
    shape = selection.get("lookahead", {})
    if not isinstance(shape, dict) or (selected_arm != "lookahead" and shape):
        raise ValueError("lookahead settings require the lookahead arm")
    if shared_shape is not None and selected_arm == "lookahead":
        if shape.get("backbone_layout") != "hrm_cycle":
            raise ValueError("small search Lookahead requires the hrm_cycle layout")
        common = dict(hidden_size=shared_shape.hidden_size,
                      intermediate_size=shared_shape.intermediate_size,
                      num_attention_heads=shared_shape.num_heads,
                      h_layers=shared_shape.h_layers, l_layers=shared_shape.l_layers,
                      l_cycles=shared_shape.l_cycles,
                      num_hidden_layers=shared_shape.h_layers + shared_shape.l_layers)
        if any(key in shape and shape[key] != value for key, value in common.items()):
            raise ValueError("Lookahead dimensions conflict with the shared HRM backbone")
        shape = {**shape, **common}
    architecture = LookaheadArchitecture(**shape) if selected_arm == "lookahead" else None
    loss_settings = selection.get("losses", {})
    if (not isinstance(loss_settings, dict)
            or loss_settings.keys() - {"draft_loss_weight", "future_loss_weight", "refined_future_loss_weight",
                                       "auxiliary_loss_passes", "auxiliary_loss_weighting"}):
        raise ValueError("losses accepts loss weights, auxiliary_loss_passes and auxiliary_loss_weighting only")
    if selected_arm != "lookahead" and "losses" in selection:
        raise ValueError("auxiliary losses require the lookahead arm")
    losses = LookaheadLosses(**loss_settings) if selected_arm == "lookahead" else None
    if losses is not None:
        LookaheadConfig(refiner_variant=architecture.refiner_variant,
                        pseudo_initializer="A3" if architecture.refiner_variant == "R2" else "A2",
                        num_passes=architecture.num_passes,
                        num_refiner_layers=architecture.num_refiner_layers,
                        latent_horizon=architecture.latent_horizon,
                        thinking_positions=architecture.thinking_positions,
                        thinking_selection=architecture.thinking_selection,
                        refiner_memory=architecture.refiner_memory,
                        refiner_memory_only=architecture.refiner_memory_only,
                        **asdict(losses))
    if "fbw" in selection and selected_arm != "hrm_fbw":
        raise ValueError("fbw settings require the hrm_fbw arm")
    fbw_settings = selection.get("fbw", {})
    if not isinstance(fbw_settings, dict) or fbw_settings.keys() - {"num_passes", "feedback_sources"}:
        raise ValueError("fbw accepts only num_passes and feedback_sources")
    fbw = HRMFeedback(**fbw_settings) if selected_arm == "hrm_fbw" else None
    schedule = selection.get("pass_schedule")
    if schedule is not None:
        if architecture is not None and architecture.refiner_variant == "R2":
            raise ValueError("R2 latent horizon is independent of K; outer pass schedules are unsupported")
        if selected_arm not in {"lookahead", "hrm_fbw"}:
            raise ValueError("pass_schedule requires the lookahead or hrm_fbw arm")
        schedule = PassSchedule.from_dict(schedule, max_passes=(fbw or architecture).num_passes)
    if continuation is not None:
        if selected_arm != "hrm_fbw" or schedule is not None or fbw.num_passes != 3:
            raise ValueError("continuation requires HRM-FBW K3 without another pass_schedule")
        continuation = Continuation.from_dict(continuation)
    kv_reuse = None
    arch = overrides.get("arch", {})
    if "kv_reuse_cycle_sources" in arch:
        if selected_arm != "hrm":
            raise ValueError("kv_reuse_cycle_sources requires the native HRM arm")
        kv_reuse = CycleKVReuse(arch["kv_reuse_cycle_sources"])
        kv_reuse.validate_arch(arch)
    experiment = Experiment(selected_arm, architecture, schedule, losses, fbw, continuation,
                            max_grad_norm, recipe_profile,
                            shared_shape if selected_arm == "hrm" else None, reference, kv_reuse)
    for key in ("defaults", "hydra"):
        overrides.pop(key, None)
    # Match both stack depths for hrm_cycle Lookahead; other arms retain the
    # native H18/L15 scaffold. Learning recipes are validated separately.
    scaffold_h = (architecture.h_layers
                  if architecture is not None and architecture.backbone_layout == "hrm_cycle"
                  else 18)
    scaffold_l = (architecture.l_layers
                  if architecture is not None and architecture.backbone_layout == "hrm_cycle"
                  else 15)
    scaffold = deepcopy(overrides.get("arch"))
    if isinstance(scaffold, dict):
        scaffold.pop("kv_reuse_cycle_sources", None)
        if shared_shape is not None:
            scaffold_h, scaffold_l = shared_shape.h_layers, shared_shape.l_layers
            shape_keys = (("hidden_size", "num_heads", "expansion", "H_cycles", "L_cycles")
                          if recipe_profile == "small_search_1epoch" else ("H_cycles",))
            for key in shape_keys:
                scaffold.pop(key)
        bp_keys = ("bp_min_steps", "bp_max_steps", "bp_warmup_ratio")
        bp = {key: scaffold.pop(key) for key in bp_keys if key in scaffold}
        full_bp = shared_shape.full_bp_steps if shared_shape else 8
        if (bp or (shared_shape is not None and selected_arm == "hrm")) and (
            selected_arm != "hrm"
            or bp != {"bp_min_steps": full_bp, "bp_max_steps": full_bp, "bp_warmup_ratio": 0.0}
            or type(bp.get("bp_min_steps")) is not int
            or type(bp.get("bp_max_steps")) is not int
            or type(bp.get("bp_warmup_ratio")) not in (int, float)
        ):
            raise ValueError(f"explicit BP overrides require native HRM with min=max={full_bp} and warmup=0")
    if scaffold != {
        "half_layers": False, "n_layers": scaffold_l,
        "H_override": {"n_layers": scaffold_h}, "attn_type": "causal",
    }:
        raise ValueError(f"official experiments require the HRM H{scaffold_h}/L{scaffold_l} causal scaffold")
    return overrides, experiment


def validate_recipe(config, recipe_profile="official_recipe"):
    if not isinstance(recipe_profile, str) or recipe_profile not in RECIPE_PROFILES:
        raise ValueError("unknown recipe_profile")
    recipe = RECIPE_PROFILES[recipe_profile]
    if any(getattr(config, key) != value for key, value in recipe.items()):
        raise ValueError(f"{recipe_profile} learning-recipe drift")
    if config.resume_from:
        raise ValueError("this entrypoint does not silently resume/replay source epochs")
    if not config.data.target_only:
        raise ValueError("official recipe supervises response tokens only")


def resolve_tracking_project(configured, resume_tracking=None):
    """Fresh runs honor the preset; resumes retain their saved W&B identity."""
    project = resume_tracking["project"] if resume_tracking else configured or "causal_hrm_text"
    if not isinstance(project, str) or not project.strip() or "/" in project:
        raise ValueError("W&B project must be a nonempty project name")
    return project


def tracking_tags(purpose, arm, gpu_name, extra="", *, recipe_profile="official_recipe"):
    tags = [purpose, "causal_hrm_text", recipe_profile, arm, "flex_causal"]
    hardware = gpu_name.lower().replace("nvidia", "").strip().replace(" ", "_")
    tags.append(hardware)
    for tag in extra.split(","):
        tag = tag.strip()
        if tag and tag not in {"debug", "product"} and tag not in tags:
            tags.append(tag)
    return tags


def main():
    """Flatten local inheritance for a portable run/config.yaml snapshot."""
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    resolved = load_overrides(args.config)
    _, experiment = split_experiment(resolved)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as handle:
            yaml.safe_dump(resolved, handle, sort_keys=False)
    print(json.dumps({"architecture": experiment.receipt(),
                      "parameters": experiment.parameter_count}, indent=2))


if __name__ == "__main__":
    main()
