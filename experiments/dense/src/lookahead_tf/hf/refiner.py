"""Literal input GLU, one auxiliary fusion, and successive KV-attention/FFN blocks."""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from lookahead_tf.policy import LookaheadConfig
from loop_transformer_backbones.paper2608_08888 import FullBandwidthBackboneConfig, SiLUGatedMLP
from loop_transformer_backends.gate_diagnostics import record_gate

from .attention import AttentionLayout, attend


def _operators(config):
    if getattr(config, "backbone_profile", None) == "paper2604_vanilla":
        from loop_transformer_backbones.paper2604_21106.layers import PaperRMSNorm
        from loop_transformer_backbones.paper2604_21106.torch.block import PaperLinear

        return PaperLinear, lambda d: PaperRMSNorm(config, d, config.rms_norm_eps)
    return nn.Linear, lambda d: nn.RMSNorm(d, eps=config.rms_norm_eps)


class SquaredReLUMLP(nn.Module):
    """Two-projection FFN, matching the common backbone's activation."""

    def __init__(self, width, intermediate, linear):
        super().__init__()
        self.up_proj = linear(width, intermediate, bias=False)
        self.down_proj = linear(intermediate, width, bias=False)

    def forward(self, inputs):
        return self.down_proj(torch.relu(self.up_proj(inputs)).square())


class LookaheadFeedbackGate(nn.Module):
    """GLU with independent embedding and output RMSNorm switches (never h)."""

    def __init__(self, hidden_size: int, *, linear_type=nn.Linear,
                 normalize_embedding: bool = False, normalize_output: bool = False,
                 carry_pseudo: bool = False,
                 eps: float = 1e-6) -> None:
        super().__init__()
        self.state_proj = linear_type(hidden_size, hidden_size, bias=False)
        self.token_gate_proj = linear_type(hidden_size, hidden_size, bias=False)
        # None creates no parameters/state-dict entries and consumes no RNG.
        self.token_norm = nn.RMSNorm(hidden_size, eps=eps) if normalize_embedding else None
        self.output_norm = nn.RMSNorm(hidden_size, eps=eps) if normalize_output else None
        self.pseudo_state_proj = None
        if carry_pseudo:
            # Preserve initialization of every existing module under the same seed.
            with torch.random.fork_rng(devices=[]):
                self.pseudo_state_proj = linear_type(hidden_size, hidden_size, bias=False)
            nn.init.zeros_(self.pseudo_state_proj.weight)

    def forward(self, previous_state: Tensor, token_embedding: Tensor,
                previous_pseudo: Tensor | None = None) -> Tensor:
        if self.token_norm is not None:
            token_embedding = self.token_norm(token_embedding)
        gate = torch.sigmoid(self.token_gate_proj(token_embedding))
        record_gate(("fbw_input", "pseudo_input"), gate)
        value = self.state_proj(previous_state)
        if previous_pseudo is not None:
            if self.pseudo_state_proj is None:
                raise ValueError("Pseudo temporal carry is not enabled")
            value = value + self.pseudo_state_proj(previous_pseudo)
        fused = value * gate
        return self.output_norm(fused) if self.output_norm is not None else fused


class LookaheadAuxiliaryFusion(nn.Module):
    """Combine the real and pseudo states once, before the three-block refiner."""

    def __init__(self, config: FullBandwidthBackboneConfig, policy: LookaheadConfig,
                 *, operators=None) -> None:
        super().__init__()
        d = config.hidden_size
        linear, norm = _operators(config) if operators is None else operators
        self.state_norm = norm(d)
        self.auxiliary_norm = norm(d)
        self.auxiliary_gate = linear(2 * d, d, bias=True)
        self.auxiliary_proj = linear(d, d, bias=False)
        for module in (self.auxiliary_gate, self.auxiliary_proj):
            nn.init.normal_(module.weight, std=config.initializer_range)
        nn.init.constant_(self.auxiliary_gate.bias, policy.refiner_gate_bias)

    def forward(self, state: Tensor, auxiliary: Tensor) -> tuple[Tensor, Tensor]:
        z = self.auxiliary_norm(auxiliary)
        gate = torch.sigmoid(self.auxiliary_gate(torch.cat((self.state_norm(state), z), dim=-1)))
        record_gate("real_pseudo", gate)
        correction = gate * self.auxiliary_proj(z)
        return state + correction, correction.float().square().mean(dim=-1).sqrt()


class LookaheadRefinerBlock(nn.Module):
    """Refine the evolving fused state using one real-prefix KV bank and an FFN."""

    def __init__(self, config: FullBandwidthBackboneConfig, policy: LookaheadConfig) -> None:
        super().__init__()
        self.config = config
        d = config.hidden_size
        linear, norm = _operators(config)
        self.attention_norm = norm(d)
        self.ffn_norm = norm(d)
        self.q_proj = linear(d, d, bias=False)
        self.o_proj = linear(d, d, bias=False)
        self.paper_core = None
        if getattr(config, "backbone_profile", None) == "paper2604_vanilla":
            from loop_transformer_backbones.paper2604_21106.layers import PaperCoreAttention

            self.paper_core = PaperCoreAttention(config)
        self.mlp = (SquaredReLUMLP(
            d, policy.refiner_intermediate_size or config.intermediate_size, linear
        ) if policy.refiner_activation == "squared_relu" else SiLUGatedMLP(
            SimpleNamespace(
                hidden_size=d,
                intermediate_size=policy.refiner_intermediate_size or config.intermediate_size,
            ),
            linear_type=linear,
        ))
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=config.initializer_range)
        for module in (self.o_proj, self.mlp.down_proj):
            nn.init.normal_(module.weight, std=config.initializer_range / math.sqrt(
                2.0 * policy.num_refiner_layers))

    def _rotate_query(self, query: Tensor, positions: Tensor) -> Tensor:
        if self.paper_core is not None:
            return self.paper_core.project_positions(query.transpose(1, 2), positions)
        # The stored backbone keys already use split-half RoPE; rotate only Q.
        dim = self.config.head_dim
        inverse = self.config.rope_theta ** (
            -torch.arange(0, dim, 2, device=query.device, dtype=torch.float32) / dim
        )
        angles = positions.float().unsqueeze(-1) * inverse
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        first, second = query.chunk(2, dim=-1)
        rotated = torch.cat((-second, first), dim=-1)
        return query * angles.cos().to(query.dtype) + rotated * angles.sin().to(query.dtype)

    def forward(
        self,
        state: Tensor,
        key_value: tuple[Tensor, Tensor],
        *,
        position_ids: Tensor,
        layout: AttentionLayout,
    ) -> Tensor:
        batch, length, width = state.shape
        query = (
            self.q_proj(self.attention_norm(state))
            .view(batch, length, self.config.num_attention_heads, self.config.head_dim)
            .transpose(1, 2)
        )
        query = self._rotate_query(query, position_ids)
        key, value = key_value
        attended = (
            attend(
                query,
                key,
                value,
                layout,
                self.config.attention_dropout if self.training else 0.0,
            )
            .transpose(1, 2)
            .reshape(batch, length, width)
        )
        state = state + self.o_proj(attended)
        state = state + self.mlp(self.ffn_norm(state))
        return state


class LookaheadMemoryRefinerBlock(LookaheadRefinerBlock):
    """R0 plus causal attention over this block's inputs, with its own softmax.

    Real and memory reads share Q/O and the existing input norm. Only the new
    K/V projections and one sigmoid gate are added. In memory-only mode there
    is no real-bank read or gate: this is a pre-norm self-attention/MLP block.
    Cached K/V belongs to this
    block's input stage, never its output or another refiner block.
    """

    MEMORY_GATE_INIT = -4.0

    def __init__(self, config, policy):
        super().__init__(config, policy)
        linear, _ = _operators(config)
        kv_width = config.num_key_value_heads * config.head_dim
        self.memory_k_proj = linear(config.hidden_size, kv_width, bias=False)
        self.memory_v_proj = linear(config.hidden_size, kv_width, bias=False)
        self.memory_only = policy.refiner_memory_only
        self.memory_gate = (None if self.memory_only else
                            nn.Parameter(torch.full((1,), self.MEMORY_GATE_INIT)))
        for module in (self.memory_k_proj, self.memory_v_proj):
            nn.init.normal_(module.weight, std=config.initializer_range)

    def forward(self, state, key_value=None, *, position_ids, layout,
                past_key_value=None, use_cache=False):
        if layout.kind != "refiner":
            raise ValueError("refiner memory requires the causal real-root refiner layout")
        if (use_cache or past_key_value is not None) and torch.is_grad_enabled():
            raise ValueError("refiner memory caching is inference-only")
        batch, length, width = state.shape
        normalized = self.attention_norm(state)
        query = self.q_proj(normalized).view(
            batch, length, self.config.num_attention_heads, self.config.head_dim
        ).transpose(1, 2)
        key = self.memory_k_proj(normalized).view(
            batch, length, self.config.num_key_value_heads, self.config.head_dim
        ).transpose(1, 2)
        value = self.memory_v_proj(normalized).view(
            batch, length, self.config.num_key_value_heads, self.config.head_dim
        ).transpose(1, 2)
        query = self._rotate_query(query, position_ids)
        key = self._rotate_query(key, position_ids)
        old_length = layout.metadata.length - length
        if old_length < 0 or layout.query_length != length:
            raise ValueError("refiner memory queries must cover the full sequence or its appended suffix")
        expected_roots = torch.arange(old_length, layout.metadata.length, device=state.device)
        # Check root alignment without a per-block host/device synchronization.
        torch._assert_async((layout.roots == expected_roots).all(),
                            "refiner memory queries must cover the full sequence or its appended suffix")
        if past_key_value is not None:
            shape = (batch, self.config.num_key_value_heads, old_length, self.config.head_dim)
            if len(past_key_value) != 2 or any(x.shape != shape for x in past_key_value):
                raise ValueError("refiner memory cache shape does not match the real prefix")
            # Append into new tensors: candidate forks and the original prefix
            # remain immutable. Stored keys are already rotated/normalized.
            key = torch.cat((past_key_value[0], key), dim=2)
            value = torch.cat((past_key_value[1], value), dim=2)
        elif old_length:
            raise ValueError("missing refiner memory cache for the real prefix")
        dropout = self.config.attention_dropout if self.training else 0.0
        if self.memory_only:
            mixed = attend(query, key, value, layout, dropout)
        else:
            real = attend(query, *key_value, layout, dropout)
            memory = attend(query, key, value, layout, dropout)
            mixed = real + self.memory_gate.sigmoid().to(real.dtype) * memory
        attended = mixed.transpose(1, 2).reshape(batch, length, width)
        state = state + self.o_proj(attended)
        state = state + self.mlp(self.ffn_norm(state))
        return (state, (key, value)) if use_cache else state


class ResidualPseudoInitializer(nn.Module):
    """A1: bias-free D -> D/2 -> D residual SiLU adapter."""

    def __init__(self, config, *, linear_type=nn.Linear):
        super().__init__()
        d = config.hidden_size
        if d % 2:
            raise ValueError("A1 requires an even hidden width")
        self.down_proj = linear_type(d, d // 2, bias=False)
        self.up_proj = linear_type(d // 2, d, bias=False)

    def forward(self, state):
        return state + self.up_proj(torch.nn.functional.silu(self.down_proj(state)))


class LookaheadLatentRefinerBlock(LookaheadRefinerBlock):
    """R1: shared weights update two states; fresh local K/V, read-only real bank."""

    def __init__(self, config, policy):
        super().__init__(config, policy)
        linear, _ = _operators(config)
        kv_width = config.num_key_value_heads * config.head_dim
        self.k_proj = linear(config.hidden_size, kv_width, bias=False)
        self.v_proj = linear(config.hidden_size, kv_width, bias=False)
        for module in (self.k_proj, self.v_proj):
            nn.init.normal_(module.weight, std=config.initializer_range)

    def forward(self, state, key_value, *, position_ids, layout):
        batch, length, width = state.shape
        normalized = self.attention_norm(state)
        query = self.q_proj(normalized).view(
            batch, length, self.config.num_attention_heads, self.config.head_dim
        ).transpose(1, 2)
        key = self.k_proj(normalized).view(
            batch, length, self.config.num_key_value_heads, self.config.head_dim
        ).transpose(1, 2)
        value = self.v_proj(normalized).view_as(key.transpose(1, 2)).transpose(1, 2)
        query = self._rotate_query(query, position_ids)
        key = self._rotate_query(key, position_ids)
        # Concatenate ONE real bank with all local slots; mask enforces own-root
        # access. Never replicate the prefix bank once per root.
        key = torch.cat((key_value[0], key), dim=2)
        value = torch.cat((key_value[1], value), dim=2)
        attended = attend(
            query, key, value, layout,
            self.config.attention_dropout if self.training else 0.0,
        ).transpose(1, 2).reshape(batch, length, width)
        state = state + self.o_proj(attended)
        return state + self.mlp(self.ffn_norm(state))
