"""PreNorm, elementwise gated MHA, FP32 half-split RoPE, and SwiGLU."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from ..kv_cache import AppendKV


def initialize(weight, std):
    # Upstream common.trunc_normal_init_: fmod is intentional, not clamp.
    with torch.no_grad():
        weight.normal_().fmod_(3.0).mul_(1.014762601732121 * std)


class HRMRMSNorm(nn.Module):
    def __init__(self, eps=1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, inputs):
        return F.rms_norm(inputs, (inputs.shape[-1],), eps=self.eps)


class HRMBlock(nn.Module):
    """One shared block implementation; the caller supplies attention permissions.

    Separate G/Q/K/V parameters preserve checkpoint and optimizer grouping.
    Pack projections at execution time to issue one larger matrix multiply.
    No Q/K normalization, learned norm scales, projection biases, or softcap.
    """

    supports_preallocated_kv = True

    def __init__(self, config, *, external_kv=False):
        super().__init__()
        self.config = config
        self.external_kv = external_kv
        d, f = config.hidden_size, config.intermediate_size
        self.attn_norm = HRMRMSNorm(config.rms_norm_eps)
        self.mlp_norm = HRMRMSNorm(config.rms_norm_eps)
        self.attn = nn.ModuleDict({
            name: nn.Linear(d, d, bias=False)
            for name in (("gate", "q", "o") if external_kv else ("gate", "q", "k", "v", "o"))
        })
        self.mlp = nn.ModuleDict({
            "gate": nn.Linear(d, f, bias=False),
            "up": nn.Linear(d, f, bias=False),
            "down": nn.Linear(f, d, bias=False),
        })
        for projection in self.attn.values():
            initialize(projection.weight, 1 / math.sqrt(d))
        for name, projection in self.mlp.items():
            initialize(projection.weight, 1 / math.sqrt(f if name == "down" else d))
        inv_freq = config.rope_theta ** (
            -torch.arange(0, config.head_dim, 2, dtype=torch.float32) / config.head_dim
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def rotate(self, values, positions):
        # Keep trig and rotation in FP32 even after model.bfloat16().
        with torch.autocast(device_type=values.device.type, enabled=False):
            frequencies = positions.float()[..., None] * self.inv_freq.float()
            angles = torch.cat((frequencies, frequencies), dim=-1)[:, None]
            first, second = values.float().chunk(2, dim=-1)
            rotated = torch.cat((-second, first), dim=-1)
            return (values.float() * angles.cos() + rotated * angles.sin()).to(values.dtype)

    def _apply(self, fn, recurse=True):
        result = super()._apply(fn, recurse=recurse)
        # Recompute from integer exponents instead of upcasting rounded bf16 frequencies.
        self.inv_freq = self.config.rope_theta ** (
            -torch.arange(0, self.config.head_dim, 2, device=self.inv_freq.device,
                          dtype=torch.float32) / self.config.head_dim
        )
        return result

    def pack_projection_weights(self):
        return (
            torch.cat([self.attn[name].weight for name in
                       (("gate", "q") if self.external_kv else ("gate", "q", "k", "v"))], dim=0),
            torch.cat([self.mlp[name].weight for name in ("gate", "up")], dim=0),
        )

    def forward(self, inputs, *, position_ids, attention_operator,
                past_key_value=None, use_cache=False, external_key_value=None):
        batch, length, width = inputs.shape
        normalized = self.attn_norm(inputs)

        weights = getattr(self, "_packed_projection_weights", None)
        attention_weight = (weights[0] if weights is not None else torch.cat([
            self.attn[name].weight
            for name in (("gate", "q") if self.external_kv else ("gate", "q", "k", "v"))
        ], dim=0))
        packed = F.linear(normalized, attention_weight)

        def split_heads(projected):
            return projected.reshape(
                batch, length, self.config.num_attention_heads, self.config.head_dim
            ).transpose(1, 2)

        if self.external_kv:
            if external_key_value is None or past_key_value is not None or use_cache:
                raise ValueError("external-KV HRM blocks require a bank and cannot append their own cache")
            gate, query = (split_heads(part) for part in packed.chunk(2, dim=-1))
            query = self.rotate(query, position_ids)
            key, value = external_key_value  # Stored keys already have RoPE; keep their graph.
        else:
            if external_key_value is not None:
                raise ValueError("self-attention HRM blocks do not accept an external KV bank")
            gate, query, key, value = (split_heads(part) for part in packed.chunk(4, dim=-1))
            query, key = self.rotate(query, position_ids), self.rotate(key, position_ids)
            if isinstance(past_key_value, AppendKV):
                key, value = past_key_value.append(key, value)
            elif past_key_value is not None:
                key = torch.cat((past_key_value[0], key), dim=2)
                value = torch.cat((past_key_value[1], value), dim=2)
        attended = torch.sigmoid(gate) * attention_operator(query, key, value)
        hidden = inputs + self.attn["o"](attended.transpose(1, 2).reshape(batch, length, width))
        normalized = self.mlp_norm(hidden)
        mlp_weight = (weights[1] if weights is not None else torch.cat([
            self.mlp[name].weight for name in ("gate", "up")
        ], dim=0))
        gate, up = F.linear(normalized, mlp_weight).chunk(2, dim=-1)
        hidden = hidden + self.mlp["down"](F.silu(gate) * up)
        updated = past_key_value if isinstance(past_key_value, AppendKV) else (key, value)
        return hidden, updated if use_cache else None


class ScaledEmbedding(nn.Embedding):
    def forward(self, inputs):
        return super().forward(inputs) * math.sqrt(self.embedding_dim)


class HRMBackbone(nn.Module):
    def __init__(self, config, *, layer_type=HRMBlock):
        super().__init__()
        self.config = config
        self.embed_tokens = ScaledEmbedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.layers = nn.ModuleList(layer_type(config) for _ in range(config.num_hidden_layers))
        self.norm = HRMRMSNorm(config.rms_norm_eps)
        self.gradient_checkpointing = config.gradient_checkpointing
        for module in (self.embed_tokens, self.lm_head):
            initialize(module.weight, 1 / math.sqrt(config.hidden_size))

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def prepare_inputs(self, inputs):
        return inputs
