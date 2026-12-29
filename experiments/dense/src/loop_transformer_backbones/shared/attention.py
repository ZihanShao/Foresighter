"""Backend-independent core attention: RoPE, optional QK norm, grouped-query KV.

One implementation serves every backbone profile and every input layout
(ordinary [sequence, batch, heads, dim] batches and packed THD tokens). Profile
specifics are constructor options rather than forks of the attention math:

* ``qk_norm`` applies parameter-free RMSNorm to Q and K *after* rotation, which
  is what arXiv:2604.21106 does. Megatron's stock ``qk_layernorm`` is a learned
  norm applied *before* RoPE, so the two are not interchangeable.
* Grouped-query attention follows from the head counts of the tensors passed in:
  K/V may carry fewer heads than Q as long as the count divides evenly.
"""

import inspect

import torch
import torch.nn.functional as F
from torch import nn

from ..packing import packed_layout
from .rope import DEFAULT_ROPE_THETA, validate_rope_theta


class CoreAttention(nn.Module):
    """Full causal SDPA; CUDA dispatches to a flash kernel when supported."""

    def __init__(
        self,
        config,
        layer_number=None,
        attn_mask_type=None,
        *,
        rope_theta=None,
        qk_norm=None,
        qk_norm_eps=1e-6,
        **kwargs,
    ):
        super().__init__()
        self.rope_theta = validate_rope_theta(
            getattr(config, "rope_theta", DEFAULT_ROPE_THETA) if rope_theta is None else rope_theta)
        # Read from the config only as a default; an explicit argument pins a
        # profile regardless of what a backend config happens to carry.
        self.qk_norm = bool(getattr(config, "qk_norm", False) if qk_norm is None else qk_norm)
        self.qk_norm_eps = float(qk_norm_eps)
        self.register_buffer("cos", torch.empty(0), persistent=False)
        self.register_buffer("sin", torch.empty(0), persistent=False)

    def _rotate(self, x, positions, max_seqlen):
        # Canonical layout: [tokens, heads, channels]. Released tables are BF16
        # even in FP32 reference execution.
        dim = x.shape[-1]
        if max_seqlen is None:
            # Explicit positions (cached decoding and latent pseudo positions)
            # avoid a device-to-host max-position synchronization per layer.
            freq = 1.0 / (self.rope_theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
            angles = positions.float()[:, None] * freq
            cos, sin = angles.cos().bfloat16()[:, None, :], angles.sin().bfloat16()[:, None, :]
        else:
            if self.cos.device != x.device or self.cos.size(0) < max_seqlen:
                freq = 1.0 / (self.rope_theta ** (torch.arange(0, dim, 2, device=x.device).float() / dim))
                angles = torch.outer(torch.arange(max_seqlen, device=x.device).float(), freq)
                self.cos = angles.cos().bfloat16()[:, None, :]
                self.sin = angles.sin().bfloat16()[:, None, :]
            cos, sin = self.cos[positions], self.sin[positions]
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos + x2 * sin, x2 * cos - x1 * sin), dim=-1)

    def _project(self, x, positions, max_seqlen):
        """RoPE, then the profile's optional parameter-free QK normalization."""
        x = self._rotate(x, positions, max_seqlen)
        if not self.qk_norm:
            return x
        return F.rms_norm(x, (x.size(-1),), eps=self.qk_norm_eps)

    def project_positions(self, values, position_ids):
        """Apply the same RoPE/QK math to explicit [B,T,H,D] queries or keys."""
        batch, length, heads, dim = values.shape
        if position_ids.shape != (batch, length):
            raise ValueError("position_ids must match the batch and token dimensions")
        projected = self._project(
            values.reshape(-1, heads, dim), position_ids.reshape(-1), None,
        )
        return projected.reshape(batch, length, heads, dim).transpose(1, 2)

    @staticmethod
    def _check_heads(query, key, value):
        """Q may carry more heads than K/V; every other dimension must agree."""
        if key.shape != value.shape:
            raise ValueError("self-attention expects K and V with identical shapes")
        if query.shape[:-2] != key.shape[:-2] or query.shape[-1] != key.shape[-1]:
            raise ValueError("self-attention expects Q/K/V to differ only in head count")
        heads, kv_heads = query.shape[-2], key.shape[-2]
        if kv_heads == 0 or heads % kv_heads:
            raise ValueError(
                f"query heads ({heads}) must be a positive multiple of KV heads ({kv_heads})")

    def forward(
        self,
        query,
        key,
        value,
        attention_mask,
        *,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        if attention_bias is not None:
            raise ValueError("core attention does not implement additive attention bias")
        layout = None
        if packed_seq_params is None:
            if query.ndim != 4:
                raise ValueError("self-attention expects Q/K/V [sequence, batch, heads, dim]")
            self._check_heads(query, key, value)
            sequence, batch, heads, dim = query.shape
            # Each ordinary batch row is one independent sequence. Never infer
            # document boundaries from EOS or alter existing dense-mask semantics.
            q, k, v = (x.transpose(0, 1).reshape(-1, x.shape[2], dim) for x in (query, key, value))
            positions = torch.arange(sequence, device=query.device).repeat(batch)
            max_seqlen = sequence
        else:
            if attention_mask is not None:
                raise ValueError("packed attention uses cu_seqlens instead of a dense mask")
            if query.ndim != 3:
                raise ValueError("packed self-attention expects Q/K/V [tokens, heads, dim]")
            self._check_heads(query, key, value)
            heads, dim = query.shape[1:]
            layout = packed_layout(packed_seq_params, query.shape[0])
            indices = layout.indices.to(query.device)
            positions = layout.positions.to(query.device)[indices]
            q, k, v = (x.index_select(0, indices) for x in (query, key, value))
            max_seqlen = layout.max_seqlen

        # One RoPE / QK-normalization implementation for every input layout.
        q, k = (self._project(x, positions, max_seqlen) for x in (q, k))
        output = self._attention(q, k, v, attention_mask, layout, max_seqlen)
        if layout is not None:
            return torch.zeros_like(query).index_copy(0, indices, output)
        return output.reshape(batch, sequence, heads * dim).transpose(0, 1).contiguous()

    @staticmethod
    def _sdpa(q, k, v, mask=None):
        # Backend layout: [batch, heads, sequence, channels]. enable_gqa lets the
        # kernel broadcast KV heads instead of materializing repeated copies.
        return F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=mask is None, enable_gqa=q.shape[1] != k.shape[1])

    @staticmethod
    def _varlen_causal_kwargs(varlen_attn, grouped):
        """Express causality (and GQA) with whatever this PyTorch build accepts.

        The variable-length entry point is young and its keywords have moved
        between releases. Returning None keeps a build we cannot ask for causal
        (or grouped) attention on the correct reference path rather than
        silently computing bidirectional attention.
        """
        parameters = inspect.signature(varlen_attn).parameters
        if "window_size" in parameters:
            kwargs = {"window_size": (-1, 0)}
        elif "is_causal" in parameters:
            kwargs = {"is_causal": True}
        else:
            return None
        if grouped:
            if "enable_gqa" not in parameters:
                return None
            kwargs["enable_gqa"] = True
        return kwargs

    def _attention(self, q, k, v, attention_mask, layout, max_seqlen):
        """Dispatch canonical THD tensors; layout adaptation never changes Q/K math."""
        heads, dim = q.shape[1:]
        kv_heads = k.shape[1]
        if layout is None:
            # Fixed-length batches keep batched SDPA, including arbitrary masks.
            q, k, v = (x.reshape(-1, max_seqlen, x.shape[1], dim).transpose(1, 2)
                       for x in (q, k, v))
            mask = None
            if attention_mask is not None:
                causal = torch.ones(
                    max_seqlen, max_seqlen, device=q.device, dtype=torch.bool).tril()
                mask = ~attention_mask & causal  # Megatron True=blocked; SDPA True=allowed.
            return self._sdpa(q, k, v, mask).transpose(1, 2).reshape(-1, heads, dim)

        # Newer PyTorch provides an autograd-enabled variable-length kernel.
        # Older runtimes and FP32/CPU references use independent causal SDPA.
        varlen_attn = varlen_kwargs = None
        if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16):
            try:
                from torch.nn.attention.varlen import varlen_attn
            except ImportError:
                pass
            else:
                varlen_kwargs = self._varlen_causal_kwargs(varlen_attn, kv_heads != heads)
        if varlen_kwargs is not None:
            cu = layout.cu_seqlens.to(q.device)
            return varlen_attn(q.contiguous(), k.contiguous(), v.contiguous(),
                               cu, cu, max_seqlen, max_seqlen, **varlen_kwargs)
        lengths = [b - a for a, b in layout.spans]
        outputs = []
        for qs, ks, vs in zip(q.split(lengths), k.split(lengths), v.split(lengths)):
            out = self._sdpa(*(x.transpose(0, 1).unsqueeze(0) for x in (qs, ks, vs)))
            outputs.append(out.squeeze(0).transpose(0, 1))
        return torch.cat(outputs)
