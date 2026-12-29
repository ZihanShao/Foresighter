from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any

from loop_transformer_backends.defaults import DEFAULT_GLOBAL_BATCH_TOKENS
from loop_transformer_backends.recipes import (
    canonical_recipe_name,
    DEFAULT_RECIPE,
    LEGACY_RECIPE,
    REFERENCE_TOKENS,
    REFERENCE_WIDTH,
    recipe_defaults,
    resolve_fields,
)


@dataclass
class ArchitectureConfig:
    """Select an architecture plugin for the reusable training backend."""

    name: str
    options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("architecture.name cannot be empty")


@dataclass
class OptimizerConfig:
    """Optimizer settings owned by the reusable PyTorch distributed backend."""

    recipe: str = DEFAULT_RECIPE
    recipe_overrides: dict[str, Any] = field(default_factory=dict)
    name: str | None = None
    matrix_lr: float | None = None
    scalar_lr: float | None = None
    matrix_weight_decay: float | None = None
    scalar_weight_decay: float | None = None
    embedding_lr: float | None = None
    unembedding_lr: float | None = None
    norm_lr: float | None = None
    other_lr: float | None = None
    reference_width: int = REFERENCE_WIDTH
    reference_tokens: int = REFERENCE_TOKENS
    reference_batch_tokens: int = DEFAULT_GLOBAL_BATCH_TOKENS
    betas: tuple[float, float] | None = None
    eps: float | None = None
    normuon_momentum: float | None = None
    normuon_beta2: float | None = None
    normuon_nesterov: bool | None = None
    normuon_adjust_lr: str | None = None
    max_grad_norm: float | None = None

    def __post_init__(self) -> None:
        self.recipe = canonical_recipe_name(self.recipe)
        values = resolve_fields(self.recipe, "optimizer", asdict(self), self.recipe_overrides)
        for key, value in values.items():
            setattr(self, key, value)
        if self.name not in {"muonh", "normuon", "adamw"}:
            raise ValueError(f"Unknown optimizer {self.name!r}")
        if (
            self.recipe != LEGACY_RECIPE
            and self.name != recipe_defaults(self.recipe)["optimizer"]["name"]
        ):
            raise ValueError(
                "Optimizer family changes require a different recipe; use legacy for experiments"
            )
        if self.recipe != DEFAULT_RECIPE and (
            self.reference_width != REFERENCE_WIDTH
            or self.reference_tokens != REFERENCE_TOKENS
            or self.reference_batch_tokens != DEFAULT_GLOBAL_BATCH_TOKENS
        ):
            raise ValueError("HyperP reference fields apply only to paper2604")

    def settings(self):
        return {key: getattr(self, key) for key in recipe_defaults(self.recipe)["optimizer"]}


@dataclass
class ScheduleConfig:
    """Fields are resolved by the selected recipe, independent of architecture."""

    kind: str | None = None
    warmup_steps: int | None = None
    cooldown_fraction: float | None = None
    cooldown_style: str | None = None
    final_lr_fraction: float | None = None
    z_loss_coefficient: float | None = None
    adamc_weight_decay: bool | None = None

    def resolved(self, recipe: str, overrides=None) -> ScheduleConfig:
        values = resolve_fields(recipe, "schedule", asdict(self), overrides)
        return replace(self, **values)


def resolve_experiment_recipe(config):
    """Resolve shared sections once after architecture-specific model construction."""
    recipe = config.optimizer.recipe
    overrides = config.optimizer.recipe_overrides
    defaults = resolve_fields(recipe, "batch", overrides=overrides)
    if not config.data._explicit_sequence_length:
        config.data.sequence_length = defaults["sequence_length"]
    if not config.training._explicit_global_batch_tokens:
        config.training.global_batch_tokens = defaults["global_batch_tokens"]
    for key, obj in (("sequence_length", config.data), ("global_batch_tokens", config.training)):
        if f"batch.{key}" in overrides:
            explicit = getattr(obj, f"_explicit_{key}")
            if explicit and getattr(obj, key) != defaults[key]:
                raise ValueError(f"batch.{key} conflicts with recipe_overrides")
            setattr(obj, key, defaults[key])
    config.schedule = config.schedule.resolved(recipe, overrides)
    return config


@dataclass
class DataConfig:
    """Fixed-length binary-token data settings for the reference backend."""

    train_bin: str = "./data/train.bin"
    val_bin: str = "./data/val.bin"
    dtype: str = "uint32"
    sequence_length: int | None = None
    prepacked_next_token: bool = False
    eod_token_id: int | None = None
    shuffle: bool = True
    seed: int = 42

    def __post_init__(self):
        self._explicit_sequence_length = self.sequence_length is not None
        if self.sequence_length is None:
            self.sequence_length = recipe_defaults(DEFAULT_RECIPE)["batch"]["sequence_length"]


@dataclass
class TrainingConfig:
    """Training-loop and distributed-strategy settings."""

    output_dir: str = "./output/run"
    total_tokens: int = 200_000_000_000
    global_batch_tokens: int | None = None
    micro_batch_size: int = 1
    strategy: str = "fsdp2"
    mixed_precision: str = "bf16"
    log_every: int = 10
    eval_every: int = 500
    eval_batches: int = 20
    save_every: int = 1_000
    seed: int = 42
    resume: str | None = None

    def __post_init__(self):
        self._explicit_global_batch_tokens = self.global_batch_tokens is not None
        if self.global_batch_tokens is None:
            self.global_batch_tokens = recipe_defaults(DEFAULT_RECIPE)["batch"][
                "global_batch_tokens"
            ]
