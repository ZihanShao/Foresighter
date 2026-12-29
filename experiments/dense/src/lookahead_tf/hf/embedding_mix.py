"""Fused and embedding-bag execution options for A2 weighted lookup."""

from functools import lru_cache

import torch
from torch import nn
import torch.nn.functional as F


def a2_embedding_mix(embedding, indices, probabilities):
    """Existing lookup/multiply/reduce, retaining embedding subclass semantics."""
    values = embedding(indices)
    return (probabilities.to(values.dtype).unsqueeze(-1) * values).sum(-2)


@lru_cache(maxsize=2)
def compiled_a2_embedding_mix(*, dynamic=False):
    return torch.compile(a2_embedding_mix, fullgraph=True, dynamic=dynamic)


def weighted_embedding_sum(embedding: nn.Embedding, indices, probabilities):
    """Keep gradients to selected probabilities and the original embedding table.

    EmbeddingBag uses a different reduction order and can differ numerically
    in BF16. No new weights or detached prediction paths are introduced.
    Restricted to the plain embedding semantics qualified for this path.
    """
    if (type(embedding) is not nn.Embedding or embedding.max_norm is not None
            or embedding.padding_idx is not None or embedding.scale_grad_by_freq
            or embedding.sparse):
        raise ValueError("A2 embedding_bag requires a plain dense embedding without padding/renormalization")
    if indices.shape != probabilities.shape or indices.ndim < 2:
        raise ValueError("A2 indices and probabilities must have matching [..., top_k] shapes")
    count = indices.shape[-1]
    if count < 1:
        raise ValueError("A2 top_k must be positive")
    return F.embedding_bag(
        indices.reshape(-1, count), embedding.weight, mode="sum",
        per_sample_weights=probabilities.to(embedding.weight.dtype).reshape(-1, count),
    ).reshape(*indices.shape[:-1], embedding.embedding_dim)
