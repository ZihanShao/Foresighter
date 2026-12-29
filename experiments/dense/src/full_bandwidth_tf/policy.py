from __future__ import annotations

import bisect
import math
import random
from dataclasses import dataclass, field
from typing import Any

FBT_PROFILE = "fbt2608"


def resolve_feedback_layers(value, num_layers: int) -> tuple[int, ...]:
    """Resolve 1-based block outputs; the final entry is the normalized trunk output.

    Omitted/empty settings preserve the historical final-layer-only recurrence.
    Requiring increasing indices makes concatenation order unambiguous.
    """
    if value is None or value == "":
        return (num_layers,)
    if isinstance(value, str):
        try:
            value = tuple(int(item.strip()) for item in value.split(","))
        except ValueError as error:
            raise ValueError("feedback_layers must be comma-separated integer layer numbers") from error
    layers = tuple(value)
    if (not layers or any(type(layer) is not int or not 1 <= layer <= num_layers
                          for layer in layers)):
        raise ValueError(f"feedback_layers must contain 1-based integers in [1, {num_layers}]")
    if tuple(sorted(set(layers))) != layers:
        raise ValueError("feedback_layers must be unique and strictly increasing")
    if layers[-1] != num_layers:
        raise ValueError(f"feedback_layers must include the final layer ({num_layers})")
    return layers


def validate_feedback_layers(args) -> tuple[int, ...]:
    """Guards shared by the Megatron CLI and shell preflight."""
    layers = resolve_feedback_layers(getattr(args, "feedback_layers", None), args.num_layers)
    if len(layers) > 1:
        if getattr(args, "architecture", "full_bandwidth") != "full_bandwidth":
            raise ValueError("multi-layer feedback requires architecture=full_bandwidth")
        if (getattr(args, "tensor_model_parallel_size", 1) != 1
                or getattr(args, "pipeline_model_parallel_size", 1) != 1
                or getattr(args, "context_parallel_size", 1) != 1
                or getattr(args, "sequence_parallel", False)):
            raise ValueError("multi-layer feedback currently requires TP=PP=CP=1, no sequence parallelism")
        if getattr(args, "recompute_granularity", None):
            raise ValueError("multi-layer feedback does not support activation recomputation")
    return layers


@dataclass
class FeedbackConfig:
    """Backend-independent Full-bandwidth recurrence settings."""

    loss_weight: float = 1.0
    jitter_sigma: float = 0.02
    prefix_mixin: bool = True
    pass_mixture: dict[int, float] = field(
        default_factory=lambda: {1: 0.75, 2: 0.22, 3: 0.03}
    )
    progressive_stages: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.pass_mixture = {int(key): float(value) for key, value in self.pass_mixture.items()}
        if not self.pass_mixture or any(count < 1 for count in self.pass_mixture):
            raise ValueError("pass_mixture keys must be positive total forward-pass counts")
        total = sum(self.pass_mixture.values())
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ValueError(f"pass_mixture probabilities must sum to 1, got {total}")


class FeedbackPassScheduler:
    """Deterministically select a total pass count for an optimizer step."""

    def __init__(self, config: FeedbackConfig, seed: int = 42) -> None:
        self.default_mixture = config.pass_mixture
        self.seed = seed
        self.stages = sorted(
            config.progressive_stages,
            key=lambda item: float(item["start_fraction"]),
        )

    @staticmethod
    def _validate_mixture(raw: dict[Any, Any]) -> dict[int, float]:
        mixture = {int(key): float(value) for key, value in raw.items()}
        if any(count < 1 for count in mixture):
            raise ValueError("Pass counts must be at least one")
        if not math.isclose(sum(mixture.values()), 1.0, abs_tol=1e-6):
            raise ValueError("Pass mixture probabilities must sum to one")
        return mixture

    def mixture_at(self, step: int, total_steps: int) -> dict[int, float]:
        if not self.stages:
            return self.default_mixture
        progress = step / max(total_steps - 1, 1)
        starts = [float(item["start_fraction"]) for item in self.stages]
        index = max(0, bisect.bisect_right(starts, progress) - 1)
        return self._validate_mixture(self.stages[index]["mixture"])

    def sample(self, step: int, total_steps: int) -> int:
        mixture = self.mixture_at(step, total_steps)
        draw = random.Random(self.seed + step).random()
        cumulative = 0.0
        for pass_count, probability in sorted(mixture.items()):
            cumulative += probability
            if draw <= cumulative:
                return pass_count
        return max(mixture)



def feedback_topology(mixture, stages, eval_passes):
    """Resolve recurrence independently of the backbone, including future stages."""
    mixtures = [] if stages else [mixture]
    for stage in stages:
        if not isinstance(stage, dict) or not {"start_fraction", "mixture"} <= stage.keys():
            raise ValueError("each feedback stage needs start_fraction and mixture")
        if not 0 <= float(stage["start_fraction"]) <= 1:
            raise ValueError("feedback start_fraction must be in [0, 1]")
        mixtures.append(stage["mixture"])
    counts = set()
    for raw in mixtures:
        normalized = {int(k): float(v) for k, v in raw.items()}
        if (not normalized or any(k < 1 for k in normalized)
                or any(not math.isfinite(v) or v < 0 for v in normalized.values())
                or not math.isclose(sum(normalized.values()), 1.0, abs_tol=1e-6)):
            raise ValueError("feedback mixtures require positive pass counts and probabilities summing to one")
        counts.update(k for k, v in normalized.items() if v > 0)
    if eval_passes < 1:
        raise ValueError("feedback eval passes must be positive")
    return max(counts) > 1 or eval_passes > 1, sorted(counts)
