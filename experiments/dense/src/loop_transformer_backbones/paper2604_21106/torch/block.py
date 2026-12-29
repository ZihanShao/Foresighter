"""Plain PyTorch arXiv:2604.21106 blocks, independent of recurrence policy."""
from typing import Protocol

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ...attention import causal_attention_mask
from ..layers import PaperCoreAttention, PaperRMSNorm, squared_relu


class PaperBlockConfig(Protocol):
    hidden_size: int
    intermediate_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    attention_dropout: float
    rms_norm_eps: float


class PaperLinear(nn.Linear):
    """BF16 projections with the paper's FP32 residual stream."""

    def forward(self, inputs: Tensor) -> Tensor:
        return F.linear(inputs.to(self.weight.dtype), self.weight, self.bias)


class PaperSelfAttention(nn.Module):
    def __init__(self, config: PaperBlockConfig) -> None:
        super().__init__()
        hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.rope_theta = float(config.rope_theta)
        self.attention_dropout = config.attention_dropout
        linear = PaperLinear
        self.paper_core = PaperCoreAttention(config)
        self.q_proj = linear(hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = linear(
            hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = linear(
            hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.o_proj = linear(self.num_heads * self.head_dim, hidden_size, bias=False)
        self.register_parameter("q_bias", None)
        self.register_parameter("k_bias", None)

    def project_qkv(self, inputs):
        batch, sequence, _ = inputs.shape
        query = self.q_proj(inputs).view(batch, sequence, self.num_heads, self.head_dim)
        key = self.k_proj(inputs).view(batch, sequence, self.num_key_value_heads, self.head_dim)
        value = self.v_proj(inputs).view(batch, sequence, self.num_key_value_heads, self.head_dim)
        return query, key, value

    def forward_cached(
        self, inputs, *, position_ids, attention_operator, past_key_value=None, use_cache=False,
    ):
        """Expose differentiable K/V to a caller-owned attention layout.

        The shared core owns the paper's rotation and post-RoPE QK norm. Cached
        keys have already been projected; only new keys are rotated/normalized.
        """
        query, key, value = self.project_qkv(inputs)
        query = self.paper_core.project_positions(query, position_ids)
        key = self.paper_core.project_positions(key, position_ids)
        value = value.transpose(1, 2)
        if past_key_value is not None:
            key = torch.cat((past_key_value[0], key), dim=2)
            value = torch.cat((past_key_value[1], value), dim=2)
        attended = attention_operator(query, key, value)
        output = self.o_proj(attended.transpose(1, 2).reshape(*inputs.shape[:2], -1))
        return output, (key, value) if use_cache else None

    def forward(
        self,
        inputs: Tensor,
        *,
        position_ids: Tensor,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
        packed_seq_params=None,
    ) -> Tensor:
        batch, sequence, _ = inputs.shape
        query, key, value = self.project_qkv(inputs)
        # The shared paper core owns source-convention RoPE and post-RoPE QK norm.
        if packed_seq_params is not None:
            if batch != 1 or segment_ids is not None:
                raise ValueError("THD input requires batch=1 and boundaries from packed_seq_params")
            attended = self.paper_core(
                query.squeeze(0), key.squeeze(0), value.squeeze(0), attention_mask,
                packed_seq_params=packed_seq_params,
            )
            return self.o_proj(attended.flatten(1).unsqueeze(0))
        allowed = causal_attention_mask(inputs, attention_mask, segment_ids)
        attended = self.paper_core(
            query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
            None if allowed is None else ~allowed,
        )
        return self.o_proj(attended.transpose(0, 1))


class PaperMLP(nn.Module):
    def __init__(self, config: PaperBlockConfig) -> None:
        super().__init__()
        self.up_proj = PaperLinear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = PaperLinear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.down_proj(squared_relu(self.up_proj(inputs)))


class PaperBlock(nn.Module):
    """The paper's two-norm MHA/squared-ReLU block, shared by P/R/C."""

    def __init__(self, config: PaperBlockConfig, layer_id: int) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.attn_norm = PaperRMSNorm(config, config.hidden_size, config.rms_norm_eps)
        self.attn = PaperSelfAttention(config)
        self.mlp_norm = PaperRMSNorm(config, config.hidden_size, config.rms_norm_eps)
        self.mlp = PaperMLP(config)

    def forward_cached(self, inputs, **attention_kwargs):
        attended, cache = self.attn.forward_cached(self.attn_norm(inputs), **attention_kwargs)
        hidden = inputs + attended
        return hidden + self.mlp(self.mlp_norm(hidden)), cache

    def forward(
        self,
        inputs: Tensor,
        *,
        position_ids: Tensor,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
        packed_seq_params=None,
    ) -> Tensor:
        hidden = inputs + self.attn(
            self.attn_norm(inputs),
            position_ids=position_ids,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            packed_seq_params=packed_seq_params,
        )
        return hidden + self.mlp(self.mlp_norm(hidden))
