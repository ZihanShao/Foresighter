"""Resolve benchmark monitoring independently of model architecture settings."""
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ReferenceOptions:
    suite: str | None = None
    every: int = 1000
    weights: str = "both"
    capacity: int = 4096

    def __post_init__(self):
        if self.suite is not None and (not isinstance(self.suite, str) or not self.suite.strip()):
            raise ValueError("reference suite must be a nonempty path")
        if type(self.every) is not int or self.every < 1:
            raise ValueError("reference every must be a positive integer")
        if self.weights not in ("model", "ema", "both"):
            raise ValueError("reference weights must be model, ema or both")
        if type(self.capacity) is not int or not 2 <= self.capacity <= 4096:
            raise ValueError("reference capacity must be between 2 and 4096")

    @classmethod
    def from_dict(cls, value):
        if not isinstance(value, dict) or value.keys() - cls.__dataclass_fields__.keys():
            raise ValueError("reference_validation accepts only suite, every, weights and capacity")
        return cls(**value)


def resolve_reference_options(preset=None, parent=None, **cli):
    """Explicit CLI > saved resume policy > preset > historical defaults."""
    values = asdict(preset or ReferenceOptions())
    for source in (parent or {}, cli):
        for key in values:
            if source.get(key) is not None:
                values[key] = source[key]
    if isinstance(values["suite"], Path):
        values["suite"] = str(values["suite"])
    return ReferenceOptions(**values)
