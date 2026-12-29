"""Shared vocabulary-head objective for all backbone profiles and execution wrappers.

Call after vocabulary slicing, scaling and soft-capping. Wrappers own target
alignment and pass weighting; recipes own the coefficient. A disabled Z term
is reported as zero without evaluating a log normalizer.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor


def z_loss_enabled(coefficient: float) -> bool:
    if not math.isfinite(coefficient) or coefficient < 0:
        raise ValueError("z_loss_coefficient must be finite and nonnegative")
    return coefficient != 0


def vocabulary_loss_terms(
    logits: Tensor,
    labels: Tensor,
    *,
    compute_z_loss: bool,
    cross_entropy: Callable[[Tensor, Tensor], Tensor] | None = None,
    log_normalizer: Callable[[Tensor], Tensor] | None = None,
) -> tuple[Tensor, Tensor]:
    """Return masked CE and unscaled Z terms with the shape of aligned labels.

    Inputs are batch-major. A backend may supply vocabulary-parallel kernels.
    Some fused CE kernels mutate logits, so Z sees the original values and CE
    receives a separate copy whenever Z needs the logits for backward.
    """
    valid = labels.ne(-100)
    if compute_z_loss:
        log_z = (torch.logsumexp(logits.float(), dim=-1)
                 if log_normalizer is None else log_normalizer(logits))
        z = log_z.square().masked_fill(~valid, 0.0)
    else:
        z = torch.zeros_like(labels, dtype=torch.float32)
    if cross_entropy is None:
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            labels.reshape(-1), ignore_index=-100, reduction="none",
        ).view_as(labels)
    else:
        ce = cross_entropy(labels.masked_fill(~valid, 0),
                           logits.clone() if compute_z_loss else logits)
    return ce.masked_fill(~valid, 0.0), z


def next_token_loss(
    logits: Tensor,
    labels: Tensor,
    attention_mask: Tensor | None,
    segment_ids: Tensor | None,
    labels_are_next_tokens: bool,
    *,
    compute_z_loss: bool,
) -> tuple[Tensor, Tensor]:
    """Mean CE/Z for ordinary causal LM labels or already aligned targets."""
    scores = logits if labels_are_next_tokens else logits[:, :-1]
    targets = labels.clone() if labels_are_next_tokens else labels[:, 1:].clone()
    valid = targets.ne(-100)
    if attention_mask is not None and attention_mask.ndim == 2:
        valid &= (attention_mask if labels_are_next_tokens else attention_mask[:, 1:]).bool()
    if segment_ids is not None and not labels_are_next_tokens:
        valid &= segment_ids[:, 1:].eq(segment_ids[:, :-1])
    ce, z = vocabulary_loss_terms(
        scores, targets.masked_fill(~valid, -100), compute_z_loss=compute_z_loss,
    )
    denominator = valid.sum().clamp_min(1)
    return ce.sum() / denominator, z.sum() / denominator
