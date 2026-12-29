from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, TypeVar

import yaml

from full_bandwidth_tf.policy import FeedbackConfig
from loop_transformer_backends.torch_distributed.config import (
    ArchitectureConfig,
    DataConfig,
    OptimizerConfig,
    ScheduleConfig,
    resolve_experiment_recipe,
)
from loop_transformer_backends.torch_distributed.config import (
    TrainingConfig as BackendTrainingConfig,
)


@dataclass
class ModelConfig:
    model_type: str = "full_bandwidth"
    pretrained_model_name_or_path: str | None = None
    revision: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str | None = "sdpa"
    vocab_size: int = 100_352
    hidden_size: int = 1_536
    intermediate_size: int = 6_656
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    max_position_embeddings: int = 8_192
    paper_sliding_window: int = 2_048
    paper_full_attention_interval: int = 6
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    initializer_range: float = 0.02
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = True
    gradient_checkpointing: bool = False
    hf_config_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.paper_full_attention_interval < 1:
            raise ValueError("paper_full_attention_interval must be positive")
        if not self.model_type:
            raise ValueError("model_type cannot be empty")

    def hf_config_kwargs(self) -> dict[str, Any]:
        """Translate disclosed dimensions to a standard HF config.

        Paper-only attention metadata is intentionally not forwarded: a stock
        Llama backbone does not implement the paper's periodic local/full pattern.
        Use ``hf_config_overrides`` only for fields supported by the selected HF
        architecture.
        """
        values: dict[str, Any] = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "intermediate_size": self.intermediate_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "max_position_embeddings": self.max_position_embeddings,
            "rope_theta": self.rope_theta,
            "rms_norm_eps": self.rms_norm_eps,
            "initializer_range": self.initializer_range,
            "attention_dropout": self.attention_dropout,
            "tie_word_embeddings": self.tie_word_embeddings,
            "use_cache": True,
        }
        values.update(self.hf_config_overrides)
        return values


@dataclass
class TrainingConfig(BackendTrainingConfig):
    """Reference-runner defaults for Full-bandwidth experiments."""

    output_dir: str = (
        "./output/full_bandwidth/paper-1b"
    )


@dataclass
class ExperimentConfig:
    architecture: ArchitectureConfig = field(
        default_factory=lambda: ArchitectureConfig(name="full_bandwidth")
    )
    model: ModelConfig = field(default_factory=ModelConfig)
    feedback: FeedbackConfig = field(default_factory=FeedbackConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        resolve_experiment_recipe(self)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


T = TypeVar("T")


def _construct(cls: type[T], values: dict[str, Any] | None) -> T:
    values = values or {}
    valid = {item.name for item in fields(cls)}
    unknown = set(values) - valid
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} fields: {sorted(unknown)}")
    return cls(**values)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    valid_sections = {item.name for item in fields(ExperimentConfig)}
    unknown = set(raw) - valid_sections
    if unknown:
        raise ValueError(f"Unknown config sections: {sorted(unknown)}")
    return ExperimentConfig(
        architecture=_construct(
            ArchitectureConfig,
            raw.get("architecture") or {"name": "full_bandwidth"},
        ),
        model=_construct(ModelConfig, raw.get("model")),
        feedback=_construct(FeedbackConfig, raw.get("feedback")),
        optimizer=_construct(OptimizerConfig, raw.get("optimizer")),
        schedule=_construct(ScheduleConfig, raw.get("schedule")),
        data=_construct(DataConfig, raw.get("data")),
        training=_construct(TrainingConfig, raw.get("training")),
    )
