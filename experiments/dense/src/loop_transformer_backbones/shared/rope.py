"""RoPE configuration shared by backbones. Deliberately free of torch imports."""

import math

DEFAULT_ROPE_THETA = 10000.0


def validate_rope_theta(value):
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("RoPE base must be finite and positive")
    return value
