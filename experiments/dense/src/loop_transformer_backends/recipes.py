"""Shared training recipes; no architecture or recurrence transformations.

Source: kschwethelm/looped-lm-scaling at ad7d8f3055501e4c84ced7797f772dce2f8e2107,
 scripts/base_train.py (313–371), nanochat/gpt.py (setup_optimizer).
See docs/PAPER2604.md for reference selection and fidelity boundaries.
"""

from __future__ import annotations

import math
import warnings
from copy import deepcopy
from dataclasses import asdict, dataclass

from .defaults import DEFAULT_GLOBAL_BATCH_TOKENS

DEFAULT_RECIPE = "paper2604_21106"
LEGACY_RECIPE = "legacy_normuon_wsd"
ADAM_BETAS = (0.8, 0.95)
ADAM_EPS = 1e-10
MUONH_MOMENTUM = 0.95
REFERENCE_WIDTH = 640
# Reference 0-20-0 model: 20 * (12*w*w + 2*w) + 3*w; excludes both vocab matrices.
REFERENCE_TOKENS = 10 * (20 * (12 * REFERENCE_WIDTH**2 + 2 * REFERENCE_WIDTH) + 3 * REFERENCE_WIDTH)
BASE_LRS = {"matrix": 0.014, "embedding": 0.3, "unembedding": 0.004, "norm": 0.005, "other": 0.005}

FBT_RECIPE = "paper2608_08888"
RECIPE_NAMES = (DEFAULT_RECIPE, FBT_RECIPE, LEGACY_RECIPE)

# Old names are accepted at input/checkpoint boundaries; new receipts are canonical.
RECIPE_ALIASES = {"paper2604": DEFAULT_RECIPE, "fbt2608": FBT_RECIPE}


def canonical_recipe_name(name):
    return RECIPE_ALIASES.get(name, name)


# Only this module owns training defaults. Model/feedback choices live in plugins.
# Unreported FBT details are explicit assumptions, not claims about the paper.
FBT_ASSUMPTIONS = [
    (
        "The paper does not report Adam betas/epsilon, momentum/Nesterov or NS settings; "
        "use the repository's Adam (0.9, 0.999), eps 1e-8, momentum 0.95, Nesterov."
    ),
    (
        "Embeddings and output heads use Adam (tied tensors updated once); the paper "
        "does not explicitly enumerate vocabulary-matrix routing."
    ),
    "Global gradient clipping is disabled; the FBT paper does not specify clipping.",
    "Linear cooldown is an implementation choice; only WSD duration/endpoints are reported.",
    (
        "300K is interpreted as a nominal 300000 input tokens; round up to whole "
        "distributed microbatches and report the realized batch."
    ),
    (
        "Dion and Megatron adaptive_muon use different orthogonalization kernels; "
        "optimizer semantics agree, numerical equivalence is not claimed."
    ),
]


# Pinned assumptions for the external native adapter; not reported FBT hyperparameters.
FBT_MEGATRON_KERNEL_DEFAULTS = {
    "muon_coefficient_type": "quintic",
    "muon_num_ns_steps": 5,
    "muon_extra_scale_factor": 1.0,
    "muon_split_qkv": True,
    "muon_use_syrk": False,
}


def recipe_defaults(recipe):
    recipe = canonical_recipe_name(recipe)
    if recipe not in RECIPE_NAMES:
        raise ValueError(f"Unknown training recipe {recipe!r}")
    paper = recipe == DEFAULT_RECIPE
    return {
        "optimizer": {
            "name": "muonh" if paper else "normuon",
            "matrix_lr": BASE_LRS["matrix"] if paper else 0.01,
            "scalar_lr": None if paper else 5e-4,
            "matrix_weight_decay": 0.0 if paper else 0.01,
            "scalar_weight_decay": 0.0,
            **{
                f"{role}_lr": BASE_LRS[role] if paper else 5e-4
                for role in ("embedding", "unembedding", "norm", "other")
            },
            "betas": ADAM_BETAS if paper else (0.9, 0.999),
            "eps": ADAM_EPS if paper else 1e-8,
            "normuon_momentum": MUONH_MOMENTUM,
            "normuon_beta2": 0.95,
            "normuon_nesterov": True,
            "normuon_adjust_lr": "spectral_norm",
            "max_grad_norm": None,
        },
        "schedule": {
            "kind": "linear" if paper else "WSD",
            "warmup_steps": 0 if paper else 200,
            "cooldown_fraction": 0.0 if paper else 0.25,
            "cooldown_style": "linear",
            "final_lr_fraction": 0.1 if paper else 0.0,
            "z_loss_coefficient": 0.0 if paper else 1e-5,
            "adamc_weight_decay": not paper,
        },
        "batch": {
            "global_batch_tokens": 300000 if recipe == FBT_RECIPE else DEFAULT_GLOBAL_BATCH_TOKENS,
            "sequence_length": 8192 if recipe == FBT_RECIPE else 2048,
            "round_up": recipe != DEFAULT_RECIPE,
        },
    }


def resolve_fields(recipe, section, supplied=None, overrides=None):
    """Conflicting ordinary fields fail; recipe_overrides is the deliberate escape hatch.

    Historical legacy configurations remain permissive and retain their identity.
    Overrides use section.field keys, shared across YAML, CLI and launchers.
    """
    recipe = canonical_recipe_name(recipe)
    defaults = recipe_defaults(recipe)
    overrides = overrides or {}
    if not isinstance(overrides, dict):
        raise TypeError("recipe_overrides must be an object mapping section.field to values")
    known = {f"{s}.{k}" for s, values in defaults.items() for k in values}
    unknown = set(overrides) - known
    if unknown:
        raise ValueError(f"Unknown recipe_overrides fields: {sorted(unknown)}")
    unsupported = set()
    if recipe == DEFAULT_RECIPE:
        unsupported = {
            "optimizer.name",
            "optimizer.scalar_lr",
            "optimizer.matrix_weight_decay",
            "optimizer.scalar_weight_decay",
            "optimizer.normuon_momentum",
            "optimizer.normuon_beta2",
            "optimizer.normuon_nesterov",
            "optimizer.normuon_adjust_lr",
            "batch.round_up",
        }
    elif recipe == FBT_RECIPE:
        unsupported = {
            "optimizer.name",
            "optimizer.embedding_lr",
            "optimizer.unembedding_lr",
            "optimizer.norm_lr",
            "optimizer.other_lr",
            "optimizer.normuon_adjust_lr",
            "batch.round_up",
        }
    for key in unsupported & overrides.keys():
        scope, field = key.split(".")
        if overrides[key] != defaults[scope][field]:
            raise ValueError(f"{recipe} cannot implement override {key}; choose another recipe")
    values = deepcopy(defaults[section])
    for key, value in (supplied or {}).items():
        if key not in values or value is None:
            continue
        if key == "betas":
            value = tuple(value)
        expected = overrides.get(f"{section}.{key}", values[key])
        if key == "betas":
            expected = tuple(expected)
        if recipe != LEGACY_RECIPE and value != expected:
            raise ValueError(
                f"{recipe}: {section}.{key}={value!r} conflicts with recipe value "
                f"{expected!r}; use recipe_overrides: {{'{section}.{key}': {value!r}}}"
            )
        values[key] = value
    for key in values:
        if f"{section}.{key}" in overrides:
            values[key] = overrides[f"{section}.{key}"]
    if section == "optimizer":
        values["betas"] = tuple(values["betas"])
    validate_settings(section, values)
    return values


def validate_settings(section, values):
    """Validate the portable schema before a backend applies any settings."""
    if section == "batch":
        for key in ("global_batch_tokens", "sequence_length"):
            if type(values[key]) is not int or values[key] <= 0:
                raise ValueError(f"batch.{key} must be a positive integer")
    elif section == "optimizer":
        for key, value in values.items():
            numeric = (key.endswith("_lr") and key != "normuon_adjust_lr") or key.endswith(
                "weight_decay"
            )
            if numeric and value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"optimizer.{key} must be finite and nonnegative")
        for key in ("normuon_momentum", "normuon_beta2"):
            if not 0 <= values[key] < 1:
                raise ValueError(f"optimizer.{key} must be in [0, 1)")
        if len(values["betas"]) != 2 or any(not 0 <= b < 1 for b in values["betas"]):
            raise ValueError("optimizer.betas must contain two numbers in [0, 1)")
        if not math.isfinite(values["eps"]) or values["eps"] <= 0:
            raise ValueError("optimizer.eps must be positive and finite")
        if values["max_grad_norm"] is not None and (
            not math.isfinite(values["max_grad_norm"]) or values["max_grad_norm"] <= 0
        ):
            raise ValueError("optimizer.max_grad_norm must be positive or null (disabled)")
    elif section == "schedule":
        if values["kind"] not in {"linear", "WSD"}:
            raise ValueError("schedule.kind must be linear or WSD")
        if values["cooldown_style"] not in {"linear", "cosine"}:
            raise ValueError("schedule.cooldown_style must be linear or cosine")
        if type(values["warmup_steps"]) is not int or values["warmup_steps"] < 0:
            raise ValueError("schedule.warmup_steps must be a nonnegative integer")
        if not 0 <= values["cooldown_fraction"] < 1:
            raise ValueError("schedule.cooldown_fraction must be in [0, 1)")
        if not 0 <= values["final_lr_fraction"] <= 1:
            raise ValueError("schedule.final_lr_fraction must be in [0, 1]")
        if not math.isfinite(values["z_loss_coefficient"]) or values["z_loss_coefficient"] < 0:
            raise ValueError("schedule.z_loss_coefficient must be finite and nonnegative")


def batch_geometry(recipe, requested_tokens, sequence_length, micro_batch_size=1, data_parallel=1):
    recipe = canonical_recipe_name(recipe)
    if any(
        not isinstance(x, int) or x <= 0
        for x in (requested_tokens, sequence_length, micro_batch_size, data_parallel)
    ):
        raise ValueError("Batch dimensions must be positive integers")
    quantum = sequence_length * micro_batch_size * data_parallel
    if recipe == DEFAULT_RECIPE and requested_tokens % quantum:
        raise ValueError("global_batch_tokens must be divisible by micro-batch tokens across ranks")
    return math.ceil(requested_tokens / quantum) * quantum


def schedule_values(step, total_steps, settings):
    """Zero-based actual updates; shared by both backends."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    warmup = settings["warmup_steps"]
    start = int(total_steps * (1 - settings["cooldown_fraction"]))
    if settings["kind"] == "linear" and warmup >= total_steps:
        raise ValueError("warmup must leave at least one scheduled update")
    if settings["kind"] == "WSD" and warmup > start:
        raise ValueError("warmup overlaps WSD cooldown; explicitly override schedule.warmup_steps")
    cooldown = settings["kind"] == "WSD" and settings["cooldown_fraction"] > 0 and step >= start
    if step < warmup:
        scale = (step + 1) / max(warmup, 1)
    elif settings["kind"] == "linear":
        progress = min(max((step - warmup) / max(total_steps - 1 - warmup, 1), 0), 1)
        scale = 1 - (1 - settings["final_lr_fraction"]) * progress
    elif not cooldown:
        scale = 1.0
    else:
        progress = (
            1.0
            if start == total_steps - 1
            else min(max((step - start) / (total_steps - 1 - start), 0), 1)
        )
        decay = (
            0.5 * (1 + math.cos(math.pi * progress))
            if settings["cooldown_style"] == "cosine"
            else 1 - progress
        )
        scale = settings["final_lr_fraction"] + (1 - settings["final_lr_fraction"]) * decay
    z_loss = settings["z_loss_coefficient"] if cooldown or settings["kind"] == "linear" else 0.0
    wd_scale = scale if cooldown and settings["adamc_weight_decay"] else 1.0
    return scale, wd_scale, cooldown, z_loss


def recipe_metadata(
    recipe,
    optimizer,
    schedule,
    *,
    width,
    total_tokens,
    batch_tokens,
    requested_batch_tokens=None,
    sequence_length=None,
    overrides=None,
    transfer=None,
):
    recipe = canonical_recipe_name(recipe)
    defaults = recipe_defaults(recipe)
    base = {role: optimizer[f"{role}_lr"] for role in BASE_LRS}
    if recipe == DEFAULT_RECIPE:
        transfer = transfer or Paper2604Transfer(width, total_tokens, batch_tokens)
        result = transfer.metadata(base)
    else:
        peaks = {
            role: optimizer["matrix_lr"] if role == "matrix" else optimizer["scalar_lr"]
            for role in BASE_LRS
        }
        result = {
            "recipe": recipe,
            "base_lrs": peaks,
            "peak_lrs": peaks,
            "width": width,
            "total_tokens": total_tokens,
            "batch_tokens": batch_tokens,
        }
    deviations = dict(overrides or {})
    requested_batch_tokens = requested_batch_tokens or batch_tokens
    for key, value in (
        ("global_batch_tokens", requested_batch_tokens),
        ("sequence_length", sequence_length),
    ):
        if value is not None and value != defaults["batch"][key]:
            deviations[f"batch.{key}"] = value
    result.update(
        optimizer=optimizer,
        schedule=schedule,
        warmup_steps=schedule["warmup_steps"],
        final_lr_fraction=schedule["final_lr_fraction"],
        group_weight_decay={
            role: optimizer["matrix_weight_decay"]
            if role == "matrix"
            else optimizer["scalar_weight_decay"]
            for role in BASE_LRS
        },
        recipe_overrides=deviations,
        requested_batch_tokens=requested_batch_tokens,
        sequence_length=sequence_length,
        batch_assumptions=defaults["batch"],
        lr_transfer="mup_hyperp_released_source" if recipe == DEFAULT_RECIPE else "none",
        assumptions=FBT_ASSUMPTIONS if recipe == FBT_RECIPE else [],
        backend_kernel_assumptions=(FBT_MEGATRON_KERNEL_DEFAULTS if recipe == FBT_RECIPE else {}),
        paper_settings_overridden=bool(deviations),
    )
    if deviations:
        warnings.warn(
            f"{recipe} explicit recipe deviations: {deviations}", UserWarning, stacklevel=2
        )
    return result


@dataclass(frozen=True)
class Paper2604Transfer:
    width: int
    total_tokens: int
    batch_tokens: int = DEFAULT_GLOBAL_BATCH_TOKENS
    reference_width: int = REFERENCE_WIDTH
    reference_tokens: int = REFERENCE_TOKENS
    reference_batch_tokens: int = DEFAULT_GLOBAL_BATCH_TOKENS

    def __post_init__(self):
        for name, value in asdict(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")

    def peak_lrs(self, base_lrs=None):
        base = BASE_LRS if base_lrs is None else base_lrs
        width = (self.width / self.reference_width) ** -0.5
        batch = (self.batch_tokens / self.reference_batch_tokens) ** 0.558
        data = (self.total_tokens / self.reference_tokens) ** -0.32
        # Upstream passes batch correction to embed/head, but not norms.
        return {
            "matrix": base["matrix"] * batch * data,
            "embedding": base["embedding"] * width * batch,
            "unembedding": base["unembedding"] * width * batch,
            "norm": base["norm"] * width,
            "other": base["other"] * width,
        }

    def metadata(self, base_lrs=None):
        return {
            "recipe": DEFAULT_RECIPE,
            **asdict(self),
            "base_lrs": dict(BASE_LRS if base_lrs is None else base_lrs),
            "peak_lrs": self.peak_lrs(base_lrs),
            "reference": "paper vanilla 0-20-0 at width 640; configurable token anchor",
            "tied_embedding_policy": "unembedding (one AdamW update)",
            "other_parameter_policy": "norm LR (extension for non-paper scalars/biases)",
            "weight_decay": 0.0,
            "warmup_steps": 0,
            "final_lr_fraction": 0.1,
        }


def linear_multiplier(step: float, total_steps: int) -> float:
    """Zero-based optimizer updates: first peak, last 10%; one update uses peak."""
    if total_steps < 1:
        raise ValueError("total_steps must be positive")
    return schedule_values(step, total_steps, recipe_defaults(DEFAULT_RECIPE)["schedule"])[0]


# Canonical fields -> Megatron argument names. No architecture-dependent recipe rules.
MEGATRON_FIELDS = {
    "optimizer.matrix_lr": "lr",
    "optimizer.matrix_weight_decay": "weight_decay",
    "optimizer.scalar_lr": "feedback_scalar_lr",
    "optimizer.scalar_weight_decay": "feedback_scalar_weight_decay",
    "optimizer.eps": "adam_eps",
    "optimizer.normuon_momentum": "muon_momentum",
    "optimizer.normuon_beta2": "feedback_normuon_beta2",
    "optimizer.normuon_nesterov": "muon_nesterov",
    "schedule.kind": "lr_decay_style",
    "schedule.warmup_steps": "lr_warmup_iters",
    "schedule.cooldown_style": "lr_wsd_decay_style",
    "schedule.z_loss_coefficient": "feedback_z_loss_coefficient",
}
ENV_FIELDS = {
    "TRAINING_RECIPE": "training_recipe",
    "LR": "lr",
    "WEIGHT_DECAY": "weight_decay",
    "FEEDBACK_SCALAR_LR": "feedback_scalar_lr",
    "FEEDBACK_SCALAR_WEIGHT_DECAY": "feedback_scalar_weight_decay",
    "ADAM_EPS": "adam_eps",
    "ADAM_BETA1": "adam_beta1",
    "ADAM_BETA2": "adam_beta2",
    "MUON_MOMENTUM": "muon_momentum",
    "MUON_NESTEROV": "muon_nesterov",
    "FEEDBACK_NORMUON_BETA2": "feedback_normuon_beta2",
    "LR_DECAY_STYLE": "lr_decay_style",
    "WARMUP_ITERS": "lr_warmup_iters",
    "LR_WSD_DECAY_STYLE": "lr_wsd_decay_style",
    "FEEDBACK_Z_LOSS_COEFFICIENT": "feedback_z_loss_coefficient",
    "FEEDBACK_Z_LOSS_START_FRACTION": "feedback_z_loss_start_fraction",
    "OPTIMIZER": "optimizer",
    "MIN_LR": "min_lr",
    "CLIP_GRAD": "clip_grad",
}


def megatron_defaults(recipe, overrides=None):
    recipe = canonical_recipe_name(recipe)
    opt = resolve_fields(recipe, "optimizer", overrides=overrides)
    sched = resolve_fields(recipe, "schedule", overrides=overrides)
    sections = {"optimizer": opt, "schedule": sched}
    values = {
        arg: sections[key.split(".")[0]][key.split(".")[1]] for key, arg in MEGATRON_FIELDS.items()
    }
    values.update(
        training_recipe=recipe,
        optimizer="muonh" if opt["name"] == "muonh" else "adaptive_muon",
        min_lr=(sched["final_lr_fraction"] * opt["matrix_lr"] if recipe == FBT_RECIPE else 0.0),
        adam_beta1=opt["betas"][0],
        adam_beta2=opt["betas"][1],
        clip_grad=opt["max_grad_norm"] or 0.0,
        feedback_scalar_lr=opt["scalar_lr"]
        or recipe_defaults(FBT_RECIPE)["optimizer"]["scalar_lr"],
        feedback_z_loss_start_fraction=1 - sched["cooldown_fraction"],
        adaptive_muon_moment2_method="normuon",
        adaptive_muon_beta2=opt["normuon_beta2"],
        adaptive_muon_eps=opt["eps"],
        muon_scalar_optimizer="adam",
        muon_scale_mode={"spectral_norm": "spectral", "rms_norm": "rms", None: "unit"}[
            opt["normuon_adjust_lr"]
        ],
    )
    if recipe == FBT_RECIPE:
        values.update(FBT_MEGATRON_KERNEL_DEFAULTS)
    if recipe == LEGACY_RECIPE:
        values["clip_grad"] = 1.0  # Historical Megatron/launcher default.
    return values


def launcher_batch_values(environ):
    import json

    recipe = canonical_recipe_name(environ.get("TRAINING_RECIPE") or DEFAULT_RECIPE)
    overrides = json.loads(environ.get("RECIPE_OVERRIDES") or "{}")
    batch = resolve_fields(recipe, "batch", overrides=overrides)
    seq = int(environ.get("SEQ_LENGTH") or batch["sequence_length"])
    result = {"TRAINING_RECIPE": recipe, "SEQ_LENGTH": str(seq)}
    if not environ.get("GLOBAL_BATCH_SIZE"):
        tokens = batch["global_batch_tokens"]
        if recipe != FBT_RECIPE:
            if seq <= 0 or tokens % seq:
                raise ValueError("SEQ_LENGTH must divide 262144; set GLOBAL_BATCH_SIZE explicitly")
            sequences = tokens // seq
        else:
            world = int(environ.get("GPUS_PER_NODE", 8)) * int(environ.get("NNODES", 1))
            parallel = int(environ.get("TP", 1)) * int(environ.get("PP", 1))
            if world % parallel:
                raise ValueError("world size must be divisible by TP * PP")
            sequences = (
                batch_geometry(
                    recipe, tokens, seq, int(environ.get("MICRO_BATCH_SIZE", 1)), world // parallel
                )
                // seq
            )
        result["GLOBAL_BATCH_SIZE"] = str(sequences)
        result["RECIPE_REQUESTED_BATCH_TOKENS"] = str(tokens)
    else:
        result["RECIPE_REQUESTED_BATCH_TOKENS"] = str(int(environ["GLOBAL_BATCH_SIZE"]) * seq)
    return result


def launcher_values(environ):
    import json

    recipe = canonical_recipe_name(environ.get("TRAINING_RECIPE") or DEFAULT_RECIPE)
    overrides = json.loads(environ.get("RECIPE_OVERRIDES") or "{}")
    opt = resolve_fields(recipe, "optimizer", overrides=overrides)
    sched = resolve_fields(recipe, "schedule", overrides=overrides)
    values = megatron_defaults(recipe, overrides)
    steps = int(environ["TRAIN_ITERS"])
    result = {}
    for env, arg in ENV_FIELDS.items():
        default = values[arg]
        value = environ.get(env)
        if value is not None and value != "":
            parsed = value.lower() == "true" if isinstance(default, bool) else type(default)(value)
            if recipe != LEGACY_RECIPE and parsed != default:
                key = next((k for k, v in MEGATRON_FIELDS.items() if v == arg), env)
                raise ValueError(
                    f"{recipe}: {env} conflicts with recipe; use RECIPE_OVERRIDES for {key}"
                )
            default = parsed
        result[env] = str(default).lower() if isinstance(default, bool) else str(default)
    cooldown = steps - int(steps * (1 - sched["cooldown_fraction"]))
    result["WSD_DECAY_ITERS"] = environ.get("WSD_DECAY_ITERS") or str(cooldown)
    if recipe != LEGACY_RECIPE and int(result["WSD_DECAY_ITERS"]) != cooldown:
        raise ValueError(
            "WSD_DECAY_ITERS conflicts; use RECIPE_OVERRIDES schedule.cooldown_fraction"
        )
    if recipe != LEGACY_RECIPE:
        schedule_values(0, steps, sched)
    anchors = {
        "PAPER_REFERENCE_TOKENS": REFERENCE_TOKENS,
        "PAPER_REFERENCE_WIDTH": REFERENCE_WIDTH,
        "PAPER_REFERENCE_BATCH_TOKENS": DEFAULT_GLOBAL_BATCH_TOKENS,
    }
    for key, default in anchors.items():
        result[key] = environ.get(key) or str(default)
        if recipe == FBT_RECIPE and key in environ:
            raise ValueError(f"{key} is only supported by paper2604")
    for role in ("embedding", "unembedding", "norm", "other"):
        key = f"PAPER_{role.upper()}_LR"
        result[key] = environ.get(key) or str(opt[f"{role}_lr"])
        if recipe == FBT_RECIPE and key in environ:
            raise ValueError(f"{key} is only supported by paper2604")
        if recipe == DEFAULT_RECIPE and float(result[key]) != opt[f"{role}_lr"]:
            raise ValueError(f"{key} conflicts; use RECIPE_OVERRIDES optimizer.{role}_lr")
    if recipe == DEFAULT_RECIPE and all(
        k in environ for k in ("HIDDEN_SIZE", "GLOBAL_BATCH_SIZE", "SEQ_LENGTH")
    ):
        transfer = Paper2604Transfer(
            width=int(environ["HIDDEN_SIZE"]),
            total_tokens=steps * int(environ["GLOBAL_BATCH_SIZE"]) * int(environ["SEQ_LENGTH"]),
            batch_tokens=int(environ["GLOBAL_BATCH_SIZE"]) * int(environ["SEQ_LENGTH"]),
            reference_width=int(result["PAPER_REFERENCE_WIDTH"]),
            reference_tokens=int(result["PAPER_REFERENCE_TOKENS"]),
            reference_batch_tokens=int(result["PAPER_REFERENCE_BATCH_TOKENS"]),
        )
        base = {role: opt[f"{role}_lr"] for role in BASE_LRS}
        result["MIN_LR"] = str(sched["final_lr_fraction"] * transfer.peak_lrs(base)["matrix"])
    return result


def launcher_metadata(environ):
    import json

    recipe = canonical_recipe_name(environ["TRAINING_RECIPE"])
    overrides = json.loads(environ.get("RECIPE_OVERRIDES") or "{}")
    opt = resolve_fields(recipe, "optimizer", overrides=overrides)
    sched = resolve_fields(recipe, "schedule", overrides=overrides)
    # Preserve explicit legacy values in receipts; never label an old run as FBT.
    for key, arg in MEGATRON_FIELDS.items():
        env = next((k for k, v in ENV_FIELDS.items() if v == arg), None)
        section, field = key.split(".")
        target = opt if section == "optimizer" else sched
        if env in environ and target[field] is not None:
            value = environ[env]
            target[field] = (
                value.lower() == "true"
                if isinstance(target[field], bool)
                else type(target[field])(value)
            )
    seq = int(environ["SEQ_LENGTH"])
    batch = int(environ["GLOBAL_BATCH_SIZE"]) * seq
    steps = int(environ["TRAIN_ITERS"])
    transfer = None
    if recipe == DEFAULT_RECIPE:
        transfer = Paper2604Transfer(
            int(environ["HIDDEN_SIZE"]),
            steps * batch,
            batch,
            int(environ["PAPER_REFERENCE_WIDTH"]),
            int(environ["PAPER_REFERENCE_TOKENS"]),
            int(environ["PAPER_REFERENCE_BATCH_TOKENS"]),
        )
    return recipe_metadata(
        recipe,
        opt,
        sched,
        width=int(environ["HIDDEN_SIZE"]),
        total_tokens=steps * batch,
        batch_tokens=batch,
        sequence_length=seq,
        requested_batch_tokens=int(environ.get("RECIPE_REQUESTED_BATCH_TOKENS", batch)),
        overrides=overrides,
        transfer=transfer,
    )


if __name__ == "__main__":
    import os
    import shlex
    import sys

    values = (
        launcher_batch_values(os.environ) if "--batch" in sys.argv else launcher_values(os.environ)
    )
    for key, value in values.items():
        print(f"export {key}={shlex.quote(value)}")
