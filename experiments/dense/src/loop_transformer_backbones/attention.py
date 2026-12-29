"""Explicit HF-key and Megatron-blocked mask conversion for causal attention."""
import torch
from torch import Tensor


def causal_attention_mask(
    inputs: Tensor,
    attention_mask: Tensor | None,
    segment_ids: Tensor | None,
) -> Tensor | None:
    if attention_mask is None and segment_ids is None:
        return None
    batch, sequence, _ = inputs.shape
    positions = torch.arange(sequence, device=inputs.device)
    allowed = positions.view(sequence, 1) >= positions.view(1, sequence)
    allowed = allowed.view(1, 1, sequence, sequence).expand(batch, 1, -1, -1)
    if attention_mask is not None:
        if attention_mask.ndim == 2:
            if attention_mask.shape != (batch, sequence):
                raise ValueError(
                    "2D attention_mask must have shape "
                    f"{(batch, sequence)}, got {tuple(attention_mask.shape)}"
                )
            # Hugging Face convention: nonzero means a valid key token.
            allowed = allowed & attention_mask.bool().view(batch, 1, 1, sequence)
        elif attention_mask.ndim == 4:
            if attention_mask.shape[0] not in (1, batch):
                raise ValueError("4D attention_mask batch dimension must be 1 or batch")
            if attention_mask.shape[-2:] != (sequence, sequence):
                raise ValueError(
                    "4D attention_mask query/key dimensions must both equal sequence length"
                )
            # Megatron convention: True (or a negative additive value)
            # means blocked. The leading batch dimension may be broadcast.
            blocked = (
                attention_mask if attention_mask.dtype == torch.bool else attention_mask < 0
            )
            allowed = allowed & ~blocked
        else:
            raise ValueError(
                "attention_mask must be a 2D HF key mask or 4D Megatron blocked mask"
            )
    if segment_ids is not None:
        if segment_ids.shape != (batch, sequence):
            raise ValueError(
                f"segment_ids must have shape {(batch, sequence)}, "
                f"got {tuple(segment_ids.shape)}"
            )
        same_segment = segment_ids.unsqueeze(2).eq(segment_ids.unsqueeze(1))
        allowed = allowed & same_segment.unsqueeze(1)
    return allowed
