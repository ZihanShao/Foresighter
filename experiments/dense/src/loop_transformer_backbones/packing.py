"""Validated self-attention layouts for Megatron-compatible THD inputs."""
from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class PackedLayout:
    spans: tuple[tuple[int, int], ...]
    indices: Tensor
    positions: Tensor
    segments: Tensor
    cu_seqlens: Tensor
    max_seqlen: int
    total_tokens: int


def packed_layout(params, total_tokens: int) -> PackedLayout:
    """Resolve logical lengths and optional padded storage offsets once per batch.

    Q and KV must describe identical self-attention sequences. Padding gaps are
    excluded from attention. Cached layouts are invalidated on tensor mutation.
    """
    if getattr(params, "qkv_format", None) != "thd":
        raise ValueError("packed paper attention requires qkv_format='thd'")
    if getattr(params, "local_cp_size", None) not in (None, 1):
        raise ValueError("packed paper attention requires CP=1")
    names = ("cu_seqlens_q", "cu_seqlens_kv", "cu_seqlens_q_padded", "cu_seqlens_kv_padded")
    tensors = [getattr(params, name, None) for name in names]
    for name, tensor in zip(names, tensors):
        if tensor is None and name.endswith("_padded"):
            continue
        if not isinstance(tensor, Tensor) or tensor.ndim != 1 or tensor.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"{name} must be a one-dimensional integer tensor")
    def version(t):
        try:
            return t._version
        except RuntimeError:  # Inference tensors cannot safely use the mutation cache.
            return object()
    signature = (total_tokens, *(None if t is None else (id(t), version(t)) for t in tensors),
                 getattr(params, "max_seqlen_q", None), getattr(params, "max_seqlen_kv", None))
    cached = getattr(params, "_paper_packed_layout", None)
    if cached is not None and cached[0] == signature:
        return cached[1]
    q, kv, qp, kvp = [None if t is None else t.tolist() for t in tensors]
    if q != kv or qp != kvp:
        raise ValueError("packed paper self-attention requires matching Q/KV boundaries")
    if len(q) < 2 or q[0] != 0 or any(b <= a for a, b in zip(q, q[1:])):
        raise ValueError("cu_seqlens must start at zero and have strictly increasing boundaries")
    lengths = [b - a for a, b in zip(q, q[1:])]
    offsets = q if qp is None else qp
    if (len(offsets) != len(q) or offsets[0] != 0 or offsets[-1] != total_tokens
            or any(b - a < n for a, b, n in zip(offsets, offsets[1:], lengths))):
        raise ValueError("packed storage offsets must cover the input and fit every sequence")
    maximum = max(lengths)
    for name in ("max_seqlen_q", "max_seqlen_kv"):
        if getattr(params, name, None) is not None and int(getattr(params, name)) < maximum:
            raise ValueError(f"{name} is smaller than an actual packed sequence")
    device = tensors[0].device
    spans = tuple((start, start + length) for start, length in zip(offsets, lengths))
    indices = torch.cat([torch.arange(a, b, device=device) for a, b in spans])
    positions = torch.zeros(total_tokens, dtype=torch.long, device=device)
    segments = torch.full((total_tokens,), -1, dtype=torch.long, device=device)
    for i, (a, b) in enumerate(spans):
        positions[a:b] = torch.arange(b - a, device=device)
        segments[a:b] = i
    result = PackedLayout(spans, indices, positions, segments,
                          tensors[0].to(dtype=torch.int32).contiguous(), maximum, total_tokens)
    params._paper_packed_layout = (signature, result)
    return result


def packed_model_inputs(input_ids, position_ids, params, attention_mask=None):
    """Check the model-level packed contract and generate per-sequence positions."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("packed model input must have shape [1, total_tokens]")
    if attention_mask is not None:
        raise ValueError("packed attention uses cu_seqlens; an additional dense mask is unsupported")
    layout = packed_layout(params, input_ids.shape[1])
    positions = layout.positions.to(input_ids.device).unsqueeze(0)
    if position_ids is not None and (position_ids.shape != positions.shape or not torch.equal(position_ids, positions)):
        raise ValueError("packed position_ids must restart at zero for each sequence (padding=0)")
    return layout, positions
