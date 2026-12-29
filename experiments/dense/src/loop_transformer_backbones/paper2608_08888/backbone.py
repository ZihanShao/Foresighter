"""Shared clean-room decoder backbone for arXiv:2608.08888, Appendix A."""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class FullBandwidthBackboneConfig:
    """Appendix-A decoder trunk plus explicit clean-room assumptions."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int
    sliding_window: int
    full_attention_interval: int
    rope_theta: float
    rms_norm_eps: float
    initializer_range: float
    attention_dropout: float
    tie_word_embeddings: bool
    use_cache: bool = True
    model_type: str = "full_bandwidth"
    hidden_act: str = "silu"

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


class GatedGroupedQueryAttention(nn.Module):
    """GQA with per-head output gates, QK RMSNorm, RoPE, and local attention."""

    def __init__(
        self,
        config: FullBandwidthBackboneConfig,
        layer_index: int,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_index = layer_index
        self.head_dim = config.head_dim
        self.num_key_value_groups = (
            config.num_attention_heads // config.num_key_value_heads
        )
        self.sliding_window = (
            None
            if (layer_index + 1) % config.full_attention_interval == 0
            else config.sliding_window
        )
        self.q_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=False,
        )
        self.k_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.v_proj = nn.Linear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=False,
        )
        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=False,
        )
        self.o_proj = nn.Linear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        self.q_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    @staticmethod
    def _rotate_half(values: Tensor) -> Tensor:
        first, second = values.chunk(2, dim=-1)
        return torch.cat((-second, first), dim=-1)

    def _apply_rope(self, values: Tensor, position_ids: Tensor) -> Tensor:
        frequencies = 1.0 / (
            self.config.rope_theta
            ** (
                torch.arange(
                    0,
                    self.head_dim,
                    2,
                    device=values.device,
                    dtype=torch.float32,
                )
                / self.head_dim
            )
        )
        angles = position_ids.float().unsqueeze(-1) * frequencies
        angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
        return values * angles.cos().to(values.dtype) + self._rotate_half(
            values
        ) * angles.sin().to(values.dtype)

    def _attention_mask(
        self,
        batch_size: int,
        query_length: int,
        key_length: int,
        device: torch.device,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
    ) -> Tensor:
        past_length = key_length - query_length
        queries = torch.arange(
            past_length,
            past_length + query_length,
            device=device,
        )
        keys = torch.arange(key_length, device=device)
        allowed = keys.unsqueeze(0) <= queries.unsqueeze(1)
        if self.sliding_window is not None:
            # Match Megatron's (left, right) window convention exactly: a
            # left window of N includes keys at offsets [0, N].
            allowed &= keys.unsqueeze(0) >= (
                queries.unsqueeze(1) - self.sliding_window
            )
        allowed = allowed[None, None].expand(batch_size, 1, -1, -1).clone()
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                allowed &= attention_mask[:, None, None, :key_length].bool()
            elif attention_mask.ndim == 4:
                # Megatron-style 4D masks use True for blocked positions.
                allowed &= ~attention_mask.bool()
            else:
                raise ValueError("attention_mask must have rank 2 or 4")
        if segment_ids is not None:
            query_segments = segment_ids[:, -query_length:]
            key_segments = segment_ids[:, :key_length]
            allowed &= query_segments[:, None, :, None].eq(
                key_segments[:, None, None, :]
            )
        mask = torch.zeros_like(allowed, dtype=torch.float32)
        return mask.masked_fill(~allowed, torch.finfo(torch.float32).min)

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
    ) -> Tensor:
        """Default causal/window attention; subclasses may supply other layouts.

        Q/K already have QK normalization and RoPE applied. K/V include any
        supplied bank and still use the compact KV-head count. Keep projections,
        bank assembly, output gating and output projection in the shared forward.
        """
        if self.num_key_value_groups > 1:
            key = key.repeat_interleave(self.num_key_value_groups, dim=1)
            value = value.repeat_interleave(self.num_key_value_groups, dim=1)
        mask = self._attention_mask(
            query.shape[0],
            query.shape[2],
            key.shape[2],
            query.device,
            attention_mask,
            segment_ids,
        )
        return F.scaled_dot_product_attention(
            query,
            key,
            value,
            attn_mask=mask,
            dropout_p=self.config.attention_dropout if self.training else 0.0,
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        position_ids: Tensor,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
        past_key_value: tuple[Tensor, Tensor] | None,
        use_cache: bool,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        batch_size, query_length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(
            batch_size,
            query_length,
            self.config.num_attention_heads,
            self.head_dim,
        )
        key = self.k_proj(hidden_states).view(
            batch_size,
            query_length,
            self.config.num_key_value_heads,
            self.head_dim,
        )
        value = self.v_proj(hidden_states).view(
            batch_size,
            query_length,
            self.config.num_key_value_heads,
            self.head_dim,
        )
        gate = self.gate_proj(hidden_states).view(
            batch_size,
            query_length,
            self.config.num_attention_heads,
            self.head_dim,
        )
        query = self._apply_rope(self.q_norm(query).transpose(1, 2), position_ids)
        key = self._apply_rope(self.k_norm(key).transpose(1, 2), position_ids)
        value = value.transpose(1, 2)
        gate = gate.transpose(1, 2)

        if past_key_value is not None:
            key = torch.cat((past_key_value[0], key), dim=2)
            value = torch.cat((past_key_value[1], value), dim=2)
        next_cache = (key, value) if use_cache else None

        attended = self._attend(query, key, value, attention_mask, segment_ids)
        attended = attended * torch.sigmoid(gate.float()).to(attended.dtype)
        attended = attended.transpose(1, 2).reshape(
            batch_size,
            query_length,
            self.config.hidden_size,
        )
        return self.o_proj(attended), next_cache


class SiLUGatedMLP(nn.Module):
    def __init__(self, config: FullBandwidthBackboneConfig, *, linear_type=nn.Linear) -> None:
        super().__init__()
        self.gate_proj = linear_type(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.up_proj = linear_type(
            config.hidden_size, config.intermediate_size, bias=False
        )
        self.down_proj = linear_type(
            config.intermediate_size, config.hidden_size, bias=False
        )

    def forward(self, hidden_states: Tensor) -> Tensor:
        return self.down_proj(
            F.silu(self.gate_proj(hidden_states)) * self.up_proj(hidden_states)
        )


class FullBandwidthDecoderLayer(nn.Module):
    def __init__(
        self,
        config: FullBandwidthBackboneConfig,
        layer_index: int,
    ) -> None:
        super().__init__()
        self.self_attn = GatedGroupedQueryAttention(config, layer_index)
        self.mlp = SiLUGatedMLP(config)
        self.input_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_attention_layernorm = nn.RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        hidden_states: Tensor,
        *,
        position_ids: Tensor,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
        past_key_value: tuple[Tensor, Tensor] | None,
        use_cache: bool,
    ) -> tuple[Tensor, tuple[Tensor, Tensor] | None]:
        residual = hidden_states
        attention, next_cache = self.self_attn(
            self.input_layernorm(hidden_states),
            position_ids=position_ids,
            attention_mask=attention_mask,
            segment_ids=segment_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + attention
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states, next_cache


class FullBandwidthBackbone(nn.Module):
    """HF-compatible causal LM implementing the disclosed Appendix-A trunk."""

    _no_split_modules: ClassVar[list[str]] = ["FullBandwidthDecoderLayer"]

    def __init__(self, config: FullBandwidthBackboneConfig) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [
                FullBandwidthDecoderLayer(config, layer_index)
                for layer_index in range(config.num_hidden_layers)
            ]
        )
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight
        self.gradient_checkpointing = False
        self.reset_parameters()

    def reset_parameters(self) -> None:
        std = self.config.initializer_range
        scaled_std = std / math.sqrt(2.0 * self.config.num_hidden_layers)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0.0, std=std)
        # Clean-room depth-scaling assumption aligned with Megatron's default
        # scaled output initialization.
        for layer in self.layers:
            nn.init.normal_(layer.self_attn.o_proj.weight, mean=0.0, std=scaled_std)
            nn.init.normal_(layer.mlp.down_proj.weight, mean=0.0, std=scaled_std)

    def gradient_checkpointing_enable(self, **_: Any) -> None:
        self.gradient_checkpointing = True

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(
        self,
        input_ids: Tensor | None = None,
        inputs_embeds: Tensor | None = None,
        attention_mask: Tensor | None = None,
        segment_ids: Tensor | None = None,
        position_ids: Tensor | None = None,
        past_key_values: tuple[tuple[Tensor, Tensor], ...] | None = None,
        use_cache: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
        **_: Any,
    ) -> Any:
        if (input_ids is None) == (inputs_embeds is None):
            raise ValueError("Specify exactly one of input_ids and inputs_embeds")
        hidden_states = (
            self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        batch_size, sequence_length, _ = hidden_states.shape
        past_length = (
            0 if past_key_values is None else past_key_values[0][0].shape[2]
        )
        if position_ids is None:
            position_ids = torch.arange(
                past_length,
                past_length + sequence_length,
                device=hidden_states.device,
            ).unsqueeze(0).expand(batch_size, -1)

        all_hidden_states = [hidden_states] if output_hidden_states else None
        next_cache: list[tuple[Tensor, Tensor]] = []
        for index, layer in enumerate(self.layers):
            layer_cache = None if past_key_values is None else past_key_values[index]
            if self.gradient_checkpointing and self.training:
                hidden_states = torch.utils.checkpoint.checkpoint(
                    lambda values, current_layer=layer: current_layer(
                        values,
                        position_ids=position_ids,
                        attention_mask=attention_mask,
                        segment_ids=segment_ids,
                        past_key_value=None,
                        use_cache=False,
                    )[0],
                    hidden_states,
                    use_reentrant=False,
                )
                updated_cache = None
            else:
                hidden_states, updated_cache = layer(
                    hidden_states,
                    position_ids=position_ids,
                    attention_mask=attention_mask,
                    segment_ids=segment_ids,
                    past_key_value=layer_cache,
                    use_cache=use_cache,
                )
            if output_hidden_states:
                assert all_hidden_states is not None
                all_hidden_states.append(hidden_states)
            if use_cache:
                if updated_cache is None:
                    raise RuntimeError("Layer did not return a cache")
                next_cache.append(updated_cache)

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            assert all_hidden_states is not None
            all_hidden_states[-1] = hidden_states
        output = SimpleNamespace(
            logits=self.lm_head(hidden_states),
            hidden_states=(
                tuple(all_hidden_states) if output_hidden_states else None
            ),
            past_key_values=tuple(next_cache) if use_cache else None,
        )
        if return_dict:
            return output
        return output.logits, output.past_key_values, output.hidden_states
