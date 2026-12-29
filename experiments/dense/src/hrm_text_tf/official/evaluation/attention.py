"""Evaluation-only causal attention; caches belong to individual H/L calls."""
from __future__ import annotations

import sys
import types

import torch
import torch.nn.functional as F


def full_attention(q, k, v, is_causal=True, **unused):
    if not is_causal:
        raise ValueError("This evaluation adapter requires the trained causal architecture")
    packed = q.ndim == 3
    if packed:
        q, k, v = (x.unsqueeze(0) for x in (q, k, v))
    result = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
    ).transpose(1, 2)
    return result.squeeze(0) if packed else result


def cached_attention(q, k, v, k_cache, v_cache, cache_seqlens, causal=True,
                     read_only=False, **unused):
    if not causal:
        raise ValueError("Causal checkpoint required")
    # A fresh prompt is a single row. Avoid attention over its unused cache tail.
    if isinstance(cache_seqlens, int):
        if cache_seqlens != 0:
            raise ValueError("Integer cache lengths are only valid for fresh prefill")
        if not read_only:
            k_cache[:, :k.shape[1]].copy_(k)
            v_cache[:, :v.shape[1]].copy_(v)
        return (full_attention(q, k_cache[:, :q.shape[1]], v_cache[:, :q.shape[1]])
                if read_only else full_attention(q, k, v))
    batch, query_length, heads, dim = q.shape
    positions = cache_seqlens[:, None].long() + torch.arange(query_length, device=q.device)
    if not read_only:
        indices = positions[:, :, None, None].expand(batch, query_length, heads, dim)
        k_cache.scatter_(1, indices, k)
        v_cache.scatter_(1, indices, v)
    # Explicit absolute-position masking: is_causal=True alone would be wrong
    # for a one-token query against a longer prefix (upper-left alignment).
    allowed = torch.arange(k_cache.shape[1], device=q.device)[None, None, :] <= positions[:, :, None]
    result = F.scaled_dot_product_attention(
        q.transpose(1, 2), k_cache.transpose(1, 2), v_cache.transpose(1, 2),
        attn_mask=allowed[:, None, :, :],
    )
    return result.transpose(1, 2)


def install():
    """Install only in a fresh evaluation process, never in a live trainer."""
    if "models.layers" in sys.modules:
        raise RuntimeError("Install evaluation attention before importing the native model")
    module = types.ModuleType("models.flash_attention_prefixlm_v2")
    module.flash_attn_varlen_prefixlm = full_attention
    sys.modules[module.__name__] = module
    interface = types.ModuleType("flash_attn_interface")
    interface.flash_attn_with_kvcache = cached_attention
    sys.modules[interface.__name__] = interface
