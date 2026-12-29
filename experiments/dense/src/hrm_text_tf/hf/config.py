from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from lookahead_tf.policy import LookaheadConfig
from loop_transformer_backends.torch_distributed.config import (
    ArchitectureConfig, DataConfig, OptimizerConfig, ScheduleConfig, TrainingConfig,
    resolve_experiment_recipe,
)

UPSTREAM_REVISION = "aaa948ea674fd84b7bc455c9cfb455ecfefdf914"

# Explicit reference comparisons may change width/depth, never the block recipe.
WIDTH_COMPARISON_FIELDS = frozenset({
    "hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads",
    "initializer_range",
})


@dataclass
class ModelConfig:
    """HRM model shape, independent of Lookahead's built-in backbone profiles.

    Legacy inactive HF/paper fields remain readable for aa083bb config receipts.
    They cannot select another model or change the HRM operators.
    """

    model_type: str = "hrm_text"
    backbone_profile: str = "hrm_text"
    vocab_size: int = 65536
    hidden_size: int = 1536
    intermediate_size: int = 4096
    num_hidden_layers: int = 30
    num_attention_heads: int = 12
    num_key_value_heads: int = 12
    max_position_embeddings: int = 4096
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02551551815399144
    attention_dropout: float = 0.0
    tie_word_embeddings: bool = False
    gradient_checkpointing: bool = False
    padded_vocab_size: int | None = None
    paper_sliding_window: int = 0
    paper_full_attention_interval: int = 6
    paper_allow_ffn_override: bool = False
    pretrained_model_name_or_path: str | None = None
    revision: str | None = None
    trust_remote_code: bool = False
    attn_implementation: str | None = "sdpa"
    hf_config_overrides: dict = field(default_factory=dict)
    # num_hidden_layers counts distinct layers, not recurrent applications.
    backbone_layout: str = "sequential"
    # Pseudo branch low-state source: the stored zL_init buffer, or the real
    # branch's final low state at the same current root, including EOS targets.
    pseudo_low_source: str = "zL_init"
    l_layers: int = 15
    l_cycles: int = 3
    h_layers: int = 18
    h_cycles: int = 1
    refiner_repeats: int = 1

    @property
    def head_dim(self):
        return self.hidden_size // self.num_attention_heads

    @property
    def backbone_forward_blocks(self):
        return (self.h_cycles * (self.l_cycles * self.l_layers + self.h_layers)
                if self.backbone_layout == "hrm_cycle" else self.num_hidden_layers)

    def __post_init__(self):
        if self.model_type == "full_bandwidth":
            self.model_type = "hrm_text"  # aa083bb stored its inherited wrapper type.
        if self.model_type != "hrm_text" or self.backbone_profile != "hrm_text":
            raise ValueError("HRM ModelConfig requires model_type/backbone_profile=hrm_text")
        if self.backbone_layout not in {"sequential", "hrm_cycle"}:
            raise ValueError("backbone_layout must be sequential or hrm_cycle")
        if self.pseudo_low_source not in {"zL_init", "real_final"}:
            raise ValueError("pseudo_low_source must be zL_init or real_final")
        if self.pseudo_low_source == "real_final" and self.backbone_layout != "hrm_cycle":
            raise ValueError("pseudo_low_source=real_final requires the hrm_cycle layout")
        for name in ("l_layers", "l_cycles", "h_layers", "h_cycles", "refiner_repeats"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.backbone_layout != "hrm_cycle" and (self.h_cycles != 1 or self.refiner_repeats != 1):
            raise ValueError("repeated H/refiner execution requires the hrm_cycle layout")
        if (self.backbone_layout == "hrm_cycle"
                and self.num_hidden_layers != self.l_layers + self.h_layers):
            raise ValueError("hrm_cycle num_hidden_layers must equal l_layers + h_layers")
        for name in ("vocab_size", "hidden_size", "intermediate_size", "num_hidden_layers",
                     "num_attention_heads", "num_key_value_heads", "max_position_embeddings"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hidden_size % self.num_attention_heads or self.head_dim % 2:
            raise ValueError("HRM width must divide into even-dimensional attention heads")
        if self.tie_word_embeddings or self.num_attention_heads != self.num_key_value_heads:
            raise ValueError("hrm_text requires untied embeddings and MHA")
        if self.rms_norm_eps != 1e-6 or self.attention_dropout != 0:
            raise ValueError("hrm_text requires RMSNorm eps=1e-6 and dropout=0")
        if self.padded_vocab_size not in (None, self.vocab_size):
            raise ValueError("hrm_text does not use padded vocabulary storage")
        if self.num_hidden_layers < 3:
            raise ValueError("the matched Lookahead backbone requires at least three layers")
        if self.rope_theta <= 0 or self.initializer_range <= 0:
            raise ValueError("RoPE theta and initializer range must be positive")
        if (self.paper_sliding_window != 0 or self.paper_allow_ffn_override
                or self.pretrained_model_name_or_path or self.revision or self.trust_remote_code
                or self.hf_config_overrides or self.attn_implementation not in (None, "sdpa")):
            raise ValueError("HRM uses local full-attention blocks without paper/HF overrides")


@dataclass
class Comparison:
    experiment_label: str = "causal_hrm_text"
    arm: str = "hrm"
    h_layers: int = 18
    l_layers: int = 15
    h_cycles: int = 2
    l_cycles: int = 3
    bp_min_steps: int = 2
    bp_max_steps: int = 5
    bp_warmup_ratio: float = 0.2
    target_forward_blocks: int = 126
    parameter_tolerance: float = 0.01
    upstream_revision: str = UPSTREAM_REVISION

    def __post_init__(self):
        if self.experiment_label != "causal_hrm_text" or self.arm not in {"hrm", "lookahead"}:
            raise ValueError("comparison must select causal_hrm_text with arm=hrm or lookahead")
        for key in ("h_layers", "l_layers", "h_cycles", "l_cycles", "bp_min_steps",
                    "bp_max_steps", "target_forward_blocks"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"{key} must be a positive integer")
        if not 2 <= self.bp_min_steps <= self.bp_max_steps <= self.h_cycles * (self.l_cycles + 1):
            raise ValueError("invalid HRM backprop window")
        if not 0 <= self.bp_warmup_ratio <= 1:
            raise ValueError("invalid HRM backprop warmup")
        if not 0 < self.parameter_tolerance <= 0.01:
            raise ValueError("parameter tolerance must be in (0, 1%]")
        if self.upstream_revision != UPSTREAM_REVISION:
            raise ValueError("upstream revision does not match the implemented source")

    def bp_steps(self, step, total_steps):
        warmup = total_steps * self.bp_warmup_ratio
        progress = min(1.0, step / warmup) if warmup else 1.0
        return self.bp_min_steps + int(progress * (self.bp_max_steps - self.bp_min_steps))

    def grad_blocks(self, bp_steps):
        high = min(self.h_cycles, bp_steps - 1)
        low = min(self.h_cycles * self.l_cycles, bp_steps - high)
        return high * self.h_layers + low * self.l_layers


@dataclass
class PackedDataConfig(DataConfig):
    manifest: str = "./data/causal_hrm_text/manifest.json"
    sequence_length: int = 4096
    prepacked_next_token: bool = True
    shuffle: bool = False
    # The official sampler may already encode multiple epochs; consume every
    # imported row once. Resolve the exact LR horizon from the manifest.
    budget_from_manifest: bool = True


@dataclass
class Config:
    architecture: ArchitectureConfig = field(default_factory=lambda: ArchitectureConfig("causal_hrm_text"))
    model: ModelConfig = field(default_factory=ModelConfig)
    comparison: Comparison = field(default_factory=Comparison)
    lookahead: LookaheadConfig = field(default_factory=lambda: LookaheadConfig(
        num_passes=2, pseudo_initializer="A2", num_refiner_layers=3,
        attention_backend="sdpa_auto", refiner_memory=True, refiner_memory_only=True,
    ))
    data: PackedDataConfig = field(default_factory=PackedDataConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    # `model` always describes the model trained, including LR transfer.
    hrm_reference_model: ModelConfig | None = None

    def __post_init__(self):
        self.model.__post_init__()
        self.comparison.__post_init__()
        self.lookahead.__post_init__()
        if self.hrm_reference_model is not None:
            if self.comparison.arm != "lookahead":
                raise ValueError("hrm_reference_model is only valid for the Lookahead arm")
            self.hrm_reference_model.__post_init__()
            reference, active = asdict(self.hrm_reference_model), asdict(self.model)
            if any(reference[key] != active[key] for key in reference.keys() - WIDTH_COMPARISON_FIELDS):
                raise ValueError("HRM reference must retain the same FFN width and block/data settings")
        if self.architecture.name != "causal_hrm_text" or self.architecture.options:
            raise ValueError("use architecture.name=causal_hrm_text without options")
        resolve_experiment_recipe(self)
        if self.model.backbone_profile != "hrm_text":
            raise ValueError("both arms require the shared hrm_text block profile")
        if self.optimizer.name != "muonh" or self.optimizer.recipe != "paper2604_21106":
            raise ValueError("causal_hrm_text uses the workspace MuonH recipe")
        p = self.lookahead
        if (p.mode != "parallel" or p.pseudo_initializer != "A2" or p.refiner_variant != "R0"
                or not p.refiner_memory_only or not p.refiner_memory
                or p.refiner_activation != "swiglu"
                or p.refiner_intermediate_size not in (None, self.model.intermediate_size)
                or p.normalize_feedback_embedding or p.normalize_feedback_output):
            raise ValueError("comparison requires A2/R0 and identical HRM self-refiner blocks")
        if any((p.draft_loss_weight, p.future_loss_weight, p.refined_future_loss_weight)):
            raise ValueError("primary comparison uses D0/P0/F0; study auxiliary losses separately")
        if self.data.sequence_length > self.model.max_position_embeddings:
            raise ValueError("row length exceeds model context")
        if self.model.vocab_size == 65536 and self.data.sequence_length != 4096:
            raise ValueError("production HRM-tokenizer comparisons require fixed 4096-token rows")
        if self.lookahead.pseudo_top_k > self.model.vocab_size:
            raise ValueError("pseudo top-k exceeds vocabulary")
        if not self.data.prepacked_next_token or self.data.shuffle or self.data.eod_token_id is not None:
            raise ValueError("use explicit aligned labels/segments in fixed sampler order")
        if self.training.resume:
            raise ValueError("exact data-cursor resume is not implemented; use fresh comparison runs")
        counts = parameter_counts(self)
        if counts["relative_parameter_difference"] > self.comparison.parameter_tolerance:
            raise ValueError("HRM and Lookahead parameter counts differ by more than 1%")
        if {counts["hrm_forward_blocks"], counts["lookahead_forward_blocks"]} != {
            self.comparison.target_forward_blocks
        }:
            raise ValueError("both arms must have exactly the target number of forward blocks")

    def to_dict(self):
        result = asdict(self)
        if self.hrm_reference_model is None:
            # Preserve the serialized contract of historical same-shape configs.
            result.pop("hrm_reference_model")
        return result


def parameter_counts(config):
    m, c, p = config.model, config.comparison, config.lookahead
    reference = config.hrm_reference_model or m
    d, f, v = m.hidden_size, m.intermediate_size, m.vocab_size
    block = 5 * d * d + 3 * d * f
    embeddings = 2 * v * d
    rd = reference.hidden_size
    hrm_block = 5 * rd * rd + 3 * rd * reference.intermediate_size
    hrm_embeddings = 2 * reference.vocab_size * rd
    hrm = hrm_embeddings + (c.h_layers + c.l_layers) * hrm_block
    # A2 shares the feedback gate. Parameter-free fusion norms; gate bias is D.
    auxiliary = 5 * d * d + d
    lookahead = embeddings + (m.num_hidden_layers + p.num_refiner_layers) * block + auxiliary
    return {
        "block_parameters": block if block == hrm_block else None,
        "embedding_head_parameters": embeddings if embeddings == hrm_embeddings else None,
        "hrm_block_parameters": hrm_block, "lookahead_block_parameters": block,
        "hrm_embedding_head_parameters": hrm_embeddings,
        "lookahead_embedding_head_parameters": embeddings,
        "lookahead_auxiliary_parameters": auxiliary,
        "hrm_parameters": hrm, "lookahead_parameters": lookahead,
        "hrm_physical_blocks": c.h_layers + c.l_layers,
        "lookahead_physical_blocks": m.num_hidden_layers + p.num_refiner_layers,
        "hrm_forward_blocks": c.h_cycles * (c.l_cycles * c.l_layers + c.h_layers),
        "lookahead_forward_blocks": p.num_passes * (
            (1 + p.pseudo_branches) * m.backbone_forward_blocks
            + p.num_refiner_layers * m.refiner_repeats),
        "relative_parameter_difference": abs(hrm - lookahead) / min(hrm, lookahead),
    }


def _read(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("cyclic comparison config inheritance")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError("config must be a mapping")
    base = raw.pop("base", None)
    merged = {} if base is None else _read(path.parent / base, (*seen, path))
    for key, value in raw.items():
        if not isinstance(value, dict):
            raise ValueError(f"config section {key} must be a mapping")
        merged[key] = {**merged.get(key, {}), **value}
    return merged


def load_config(path):
    classes = dict(architecture=ArchitectureConfig, model=ModelConfig, comparison=Comparison,
                   lookahead=LookaheadConfig, data=PackedDataConfig, optimizer=OptimizerConfig,
                   schedule=ScheduleConfig, training=TrainingConfig)
    raw = _read(path)
    reference = raw.pop("hrm_reference_model", None)
    if set(raw) - classes.keys():
        raise ValueError(f"unknown config sections: {set(raw) - classes.keys()}")
    # Reference overrides inherit shared settings; serialization stores the full
    # resolved reference so future comparisons/checkpoints can detect drift.
    reference = (None if reference is None else
                 ModelConfig(**{**raw.get("model", {}), **reference}))
    return Config(**{key: classes[key](**value) for key, value in raw.items()},
                  hrm_reference_model=reference)
