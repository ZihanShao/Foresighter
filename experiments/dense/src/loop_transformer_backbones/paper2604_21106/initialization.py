"""Paper initialization in FP32 before copying to parameter storage dtype."""
import math

import torch
from torch import nn


@torch.no_grad()
def initialize_weight(weight, role="matrix"):
    sample = torch.empty_like(weight, dtype=torch.float32)
    if role == "embedding":
        nn.init.normal_(sample, std=1.0)
    elif role == "output":
        nn.init.normal_(sample, std=0.001)
    elif role == "matrix":
        bound = math.sqrt(3 / weight.shape[1])
        nn.init.uniform_(sample, a=-bound, b=bound)
    else:
        raise ValueError(f"Unknown paper parameter role: {role}")
    weight.copy_(sample)
