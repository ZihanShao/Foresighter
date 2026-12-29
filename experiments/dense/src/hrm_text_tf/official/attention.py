"""Segmented causal FlexAttention; no FA3 import or semantic fallback.

Only the attention implementation is replaced. Upstream sequence metadata is
loaded from its pinned source unchanged, and every example remains isolated.
"""

from __future__ import annotations

import ast
import sys
import types
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


@lru_cache(maxsize=1)
def compiled_attention():
    return torch.compile(flex_attention, fullgraph=True)


@lru_cache(maxsize=1)
def compiled_mask():
    return torch.compile(create_block_mask)


def make_layout(cu_seqlens, numseqs, total_seqlen, capacity, *, device):
    boundaries = cu_seqlens[: numseqs + 1].to(device=device, dtype=torch.int64)
    slots = torch.arange(capacity, device=device)
    documents = torch.bucketize(slots, boundaries[1:], right=True)
    valid = slots < total_seqlen

    def permitted(b, h, q, k):
        return (
            valid[q.clamp(max=capacity - 1)]
            & (k <= q)
            & (documents[q.clamp(max=capacity - 1)] == documents[k.clamp(max=capacity - 1)])
        )

    layout = compiled_mask()(permitted, 1, None, capacity, capacity, device=str(device))
    return layout, documents


def causal_attention(q, k, v, is_causal, *, block_mask, **unused):
    if not is_causal:
        raise ValueError("official B300 adapter supports causal attention only")
    values = [x.transpose(0, 1).unsqueeze(0) for x in (q, k, v)]
    out = compiled_attention()(*values, block_mask=block_mask)
    return out.squeeze(0).transpose(0, 1).contiguous()


def install(source: Path):
    """Provide the narrow upstream import boundary without loading Hopper CUDA."""
    name = "models.flash_attention_prefixlm_v2"
    if name in sys.modules:
        raise RuntimeError("install attention adapter before importing upstream models")
    module = types.ModuleType(name)
    module.__file__ = str(Path(__file__).resolve())
    tree = ast.parse((source / "models/flash_attention_prefixlm_v2.py").read_text())
    functions = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "compute_aux_seq_tensors_scalars"
    ]
    if len(functions) != 1:
        raise ValueError("upstream sequence-metadata helper not found")
    module.__dict__["np"] = np
    # Execute only the selected function from the verified pinned local checkout.
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), module.__dict__)  # noqa: S102
    module.flash_attn_varlen_prefixlm = causal_attention
    sys.modules[name] = module

    interface = types.ModuleType("flash_attn_interface")

    def unsupported_cache(*args, **kwargs):
        raise NotImplementedError("this training adapter does not implement inference KV cache")

    interface.flash_attn_with_kvcache = unsupported_cache
    sys.modules["flash_attn_interface"] = interface
