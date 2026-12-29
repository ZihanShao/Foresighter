"""Stateless outer-pass selection, indexed by completed optimizer updates."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from decimal import Decimal, ROUND_CEILING


@dataclass(frozen=True)
class PassStage:
    start_fraction: float
    mixture: tuple[tuple[int, float], ...]

    def to_dict(self):
        return {"start_fraction": self.start_fraction, "mixture": dict(self.mixture)}


@dataclass(frozen=True)
class PassSchedule:
    stages: tuple[PassStage, ...]
    progress: str = "optimizer_updates"

    @classmethod
    def from_dict(cls, value, *, max_passes):
        if not isinstance(value, dict) or set(value) - {"progress", "stages"}:
            raise ValueError("pass_schedule accepts only progress and stages")
        if value.get("progress", "optimizer_updates") != "optimizer_updates":
            raise ValueError("pass schedule progress must use optimizer_updates")
        raw_stages = value.get("stages")
        if not isinstance(raw_stages, list) or not raw_stages:
            raise ValueError("pass schedule requires nonempty stages")
        stages = []
        for raw in raw_stages:
            if not isinstance(raw, dict) or set(raw) != {"start_fraction", "mixture"}:
                raise ValueError("each pass stage requires start_fraction and mixture")
            start = raw["start_fraction"]
            if (type(start) not in (int, float) or not math.isfinite(start)
                    or not 0 <= start < 1 or (stages and start <= stages[-1].start_fraction)):
                raise ValueError("stage starts must be finite, strictly increasing, and in [0, 1)")
            mixture = raw["mixture"]
            if not isinstance(mixture, dict) or not mixture:
                raise ValueError("pass mixture must be a nonempty mapping")
            normalized = {}
            for count, probability in mixture.items():
                # JSON receipts stringify keys. Accept canonical integer strings only.
                if isinstance(count, str) and count.isdecimal() and str(int(count)) == count:
                    count = int(count)
                if type(count) is not int or not 1 <= count <= max_passes or count in normalized:
                    raise ValueError("mixture K must be unique integers from 1 to maximum passes")
                if (type(probability) not in (int, float) or not math.isfinite(probability)
                        or probability < 0):
                    raise ValueError("pass probabilities must be finite and nonnegative")
                normalized[count] = float(probability)
            if not math.isclose(sum(normalized.values()), 1.0, rel_tol=0, abs_tol=1e-9):
                raise ValueError("pass probabilities must sum to one")
            stages.append(PassStage(float(start), tuple(sorted(normalized.items()))))
        if stages[0].start_fraction != 0:
            raise ValueError("the first pass stage must start at zero")
        return cls(tuple(stages))

    def to_dict(self):
        return {"progress": self.progress, "stages": [s.to_dict() for s in self.stages]}

    def pin(self, total_steps, seed):
        return PinnedPassSchedule(self, total_steps, seed)


@dataclass(frozen=True)
class PinnedPassSchedule:
    schedule: PassSchedule
    total_steps: int
    seed: int
    starts: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        if type(self.total_steps) is not int or self.total_steps < 1:
            raise ValueError("pass horizon must be a positive integer")
        if type(self.seed) is not int:
            raise ValueError("pass schedule seed must be an integer")
        object.__setattr__(self, "starts", tuple(
            int((Decimal(str(s.start_fraction)) * self.total_steps).to_integral_value(
                rounding=ROUND_CEILING)) for s in self.schedule.stages
        ))

    def select(self, completed_updates):
        if type(completed_updates) is not int or completed_updates < 0:
            raise ValueError("completed_updates must be a nonnegative integer")
        stage = max(i for i, start in enumerate(self.starts) if completed_updates >= start)
        # A private counter-based draw: independent of process RNG and rank.
        key = f"hrm-lookahead-passes-v1:{self.seed}:{completed_updates}".encode()
        draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") / 2**64
        cumulative = 0.0
        positive = [(k, p) for k, p in self.schedule.stages[stage].mixture if p > 0]
        for count, probability in positive:
            cumulative += probability
            if draw < cumulative:
                return count, stage
        return positive[-1][0], stage

    def receipt(self):
        return {
            **self.schedule.to_dict(),
            "estimated_total_steps": self.total_steps,
            "seed": self.seed,
            "sampler": "sha256-counter-v1",
            "step_convention": "completed updates before the next update; first update uses zero",
            "start_completed_updates": list(self.starts),
            "first_update_per_stage": [s + 1 for s in self.starts],
            "after_horizon": "keep final mixture",
        }


def verify_rank_contract(contract):
    """Check once before variable-depth collectives; never sample per rank."""
    import torch.distributed as dist

    if not dist.is_initialized():
        return
    contracts = [None] * dist.get_world_size()
    dist.all_gather_object(contracts, contract)
    if any(item != contracts[0] for item in contracts):
        raise ValueError("Lookahead execution contract differs across ranks")


class PassAccounting:
    """Actual successful-update counts, distinct from expected mixture shares."""

    def __init__(self):
        self.counts = {}

    def add(self, passes, *, inputs, labels, examples):
        item = self.counts.setdefault(str(passes), dict(updates=0, input_tokens=0,
                                                       response_labels=0, examples=0))
        item["updates"] += 1
        item["input_tokens"] += inputs
        item["response_labels"] += labels
        item["examples"] += examples

    def receipt(self):
        return {key: dict(value) for key, value in sorted(self.counts.items())}
