from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from full_bandwidth_tf.hf.config import ModelConfig as BackboneModelConfig
from lookahead_tf.policy import LookaheadConfig
from loop_transformer_backends.torch_distributed.config import (
    ArchitectureConfig,
    DataConfig,
    OptimizerConfig,
    ScheduleConfig,
    TrainingConfig,
    resolve_experiment_recipe,
)


@dataclass
class ModelConfig(BackboneModelConfig):
    """A shared paper backbone with differentiable per-pass real KV banks."""

    backbone_profile: str = "fbt2608"
    padded_vocab_size: int | None = None
    # Explicit parameter-budget shape ablation; source-faithful defaults stay 4D.
    paper_allow_ffn_override: bool = False

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    def __post_init__(self) -> None:
        for name in (
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "max_position_embeddings",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        super().__post_init__()
        if self.backbone_profile not in ("fbt2608", "paper2604_vanilla"):
            raise ValueError("Unknown Look-ahead backbone_profile")
        if self.padded_vocab_size is not None and self.padded_vocab_size < self.vocab_size:
            raise ValueError("padded_vocab_size must cover vocab_size")
        if self.backbone_profile == "paper2604_vanilla":
            if self.tie_word_embeddings:
                raise ValueError("paper2604_vanilla requires untied embeddings")
            if self.num_key_value_heads != self.num_attention_heads:
                raise ValueError("paper2604_vanilla requires one KV head per query head")
            if not self.paper_allow_ffn_override and self.intermediate_size != 4 * self.hidden_size:
                raise ValueError("paper2604_vanilla requires FFN=4*width")
            if self.rms_norm_eps != 1e-6 or self.attention_dropout != 0:
                raise ValueError("paper2604_vanilla requires RMSNorm eps=1e-6 and dropout=0")
        elif self.padded_vocab_size not in (None, self.vocab_size):
            raise ValueError("padded vocabulary is only supported by paper2604_vanilla")
        if self.model_type != "full_bandwidth" or self.pretrained_model_name_or_path:
            raise ValueError("Look-ahead currently supports the bundled full_bandwidth backbone")
        if self.hf_config_overrides or self.trust_remote_code or self.revision:
            raise ValueError("HF loading overrides do not apply to the bundled Look-ahead backbone")
        if self.attn_implementation not in (None, "sdpa"):
            raise ValueError("Set pseudo attention through lookahead.attention_backend")
        if (self.hidden_size // self.num_attention_heads) % 2:
            raise ValueError("RoPE requires an even attention head dimension")
        if self.num_hidden_layers < 3:
            raise ValueError("Look-ahead requires at least three backbone layers")
        if not 0 <= self.attention_dropout < 1:
            raise ValueError("attention_dropout must be in [0, 1)")
        if self.paper_sliding_window < 0 or self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("invalid attention window, RoPE base, or RMSNorm epsilon")


@dataclass
class ExperimentConfig:
    architecture: ArchitectureConfig = field(
        default_factory=lambda: ArchitectureConfig(name="lookahead")
    )
    model: ModelConfig = field(default_factory=ModelConfig)
    lookahead: LookaheadConfig = field(default_factory=LookaheadConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(
        default_factory=lambda: TrainingConfig(
            output_dir="./output/lookahead/default"
        )
    )

    def __post_init__(self) -> None:
        resolve_experiment_recipe(self)
        if self.architecture.name != "lookahead" or self.architecture.options:
            raise ValueError("use architecture.name: lookahead and the lookahead config section")
        self.model.__post_init__()
        self.lookahead.__post_init__()
        self.lookahead.cache_layers(self.model.num_hidden_layers)
        if self.lookahead.pseudo_initializer == "A2" and (
            self.lookahead.pseudo_top_k > self.model.vocab_size
        ):
            raise ValueError("pseudo_top_k must not exceed the active vocabulary size")
        if self.lookahead.pseudo_initializer == "A1" and self.model.hidden_size % 2:
            raise ValueError("A1 requires an even hidden width")
        if (
            self.lookahead.mode == "parallel"
            and self.lookahead.attention_backend == "triton"
            and self.model.attention_dropout
        ):
            raise ValueError("Triton pseudo attention requires attention_dropout=0")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError("experiment configuration must be a mapping")
    defaults = ExperimentConfig()
    unknown = set(raw) - {item.name for item in fields(defaults)}
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    values = {}
    for item in fields(defaults):
        default = getattr(defaults, item.name)
        section = raw.get(item.name)
        if section is None:
            if item.name in {"optimizer", "schedule", "data", "training"}:
                section = {}
            else:
                values[item.name] = default
                continue
        if not isinstance(section, dict):
            raise TypeError(f"{item.name} must be a mapping")
        unknown = set(section) - {f.name for f in fields(default)}
        if unknown:
            raise ValueError(f"Unknown {type(default).__name__} fields: {sorted(unknown)}")
        # A recipe switch must not inherit already-resolved values from another recipe.
        inherited = asdict(default)
        if item.name in {"optimizer", "schedule"}:
            inherited = {}
        elif item.name == "data" and not default._explicit_sequence_length:
            inherited.pop("sequence_length", None)
        elif item.name == "training" and not default._explicit_global_batch_tokens:
            inherited.pop("global_batch_tokens", None)
        values[item.name] = type(default)(**(inherited | section))
    return ExperimentConfig(**values)
