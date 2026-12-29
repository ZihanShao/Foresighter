"""Backend-independent source-pinned paper2604 normalization and attention."""

import torch
import torch.nn.functional as F
from torch import nn

from ..shared.attention import CoreAttention


class PaperRMSNorm(nn.Module):
    def __init__(self, config, hidden_size, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        # Megatron Float16Module honors this marker. Source norms/stream stay FP32.
        self.weight.keep_in_fp32 = True

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), eps=self.eps) * self.weight


class PaperFinalNorm(nn.Module):
    def __init__(self, config, hidden_size, eps=1e-6):
        super().__init__()
        self.norm_recur = PaperRMSNorm(config, hidden_size, eps)
        self.norm_final = PaperRMSNorm(config, hidden_size, eps)

    def forward(self, x):
        return self.norm_final(self.norm_recur(x))


class PaperCoreAttention(CoreAttention):
    """arXiv:2604.21106 attention: the shared core pinned to the source's QK norm.

    The source normalizes Q and K with a parameter-free RMSNorm after rotation,
    so the flag is pinned here rather than read from a backend config.
    """

    def __init__(self, config, layer_number=None, attn_mask_type=None, **kwargs):
        kwargs.setdefault("qk_norm", True)
        super().__init__(config, layer_number, attn_mask_type, **kwargs)


def squared_relu(x):
    return F.relu(x).square()
