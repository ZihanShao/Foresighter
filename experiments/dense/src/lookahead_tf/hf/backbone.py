"""Shared FBT layer operators with explicit real-bank and pseudo attention reads."""

from typing import Literal

import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from loop_transformer_backbones.paper2608_08888 import (
    FullBandwidthBackbone,
    FullBandwidthBackboneConfig,
    GatedGroupedQueryAttention,
)

from .attention import AttentionLayout, AttentionPlan, attend
from .state import KVCache, RealKVBank


class LookaheadAttention(GatedGroupedQueryAttention):
    """Shared paper attention with Look-ahead permissions and kernel dispatch."""

    def _attend(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: AttentionLayout,
        segment_ids: Tensor | None,
    ) -> Tensor:
        # The layout owns document/window permissions; the shared forward owns
        # projections, RoPE, differentiable K/V banks and attention output gates.
        return attend(
            query,
            key,
            value,
            attention_mask,
            self.config.attention_dropout if self.training else 0.0,
        )


class LookaheadPasses:
    """Real/pseudo traversal, independent of the selected paper's block operators."""
    def forward(self, inputs: Tensor, *, plan: AttentionPlan) -> tuple[Tensor, RealKVBank]:
        """Real sequence execution; overrides the inherited causal-LM wrapper API."""
        return self.real_sequence(inputs, plan)

    def run_hidden(
        self,
        inputs_embeds: Tensor,
        *,
        plan: AttentionPlan,
        kind: Literal["real", "pseudo"] = "real",
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, KVCache | None]:
        """Complete real or pseudo layer traversal, without vocabulary projection.

        In training, real produces a single bank per layer and pseudo consumes it.
        Only no-grad decoding may append a real prefix.
        """
        if kind not in ("real", "pseudo"):
            raise ValueError(f"Backbone traversal must be real or pseudo, got {kind!r}")
        if past_key_values is not None and len(past_key_values) != len(self.layers):
            raise ValueError(f"{kind} bank depth must match the physical backbone depth")
        if kind == "real" and past_key_values is not None and torch.is_grad_enabled():
            raise RuntimeError("Real-cache continuation is inference-only; use model.decode")
        hidden, cache = self.prepare_inputs(inputs_embeds), []
        for index, layer in enumerate(self.layers):
            layout = plan.get(kind, self.attention_window(layer))
            positions = plan.metadata.positions[:, layout.roots] + (kind == "pseudo")
            kwargs = {
                "position_ids": positions,
                "attention_mask": layout,
                "segment_ids": None,
                "past_key_value": None if past_key_values is None else past_key_values[index],
                "use_cache": use_cache,
            }
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden, updated = checkpoint(layer, hidden, use_reentrant=False, **kwargs)
            else:
                hidden, updated = layer(hidden, **kwargs)
            if use_cache:
                cache.append(updated)
        return self.norm(hidden), tuple(cache) if use_cache else None

    def real_sequence(self, inputs: Tensor, plan: AttentionPlan) -> tuple[Tensor, RealKVBank]:
        hidden, banks = self.run_hidden(inputs, plan=plan, use_cache=True)
        return hidden, RealKVBank(banks)

    def pseudo_sequence(self, inputs: Tensor, bank: RealKVBank, plan: AttentionPlan) -> Tensor:
        hidden, _ = self.run_hidden(inputs, plan=plan, kind="pseudo", past_key_values=bank.layers)
        return hidden


class LookaheadBackbone(LookaheadPasses, FullBandwidthBackbone):
    def __init__(self, config: FullBandwidthBackboneConfig) -> None:
        super().__init__(config)
        for index, layer in enumerate(self.layers):
            attention = LookaheadAttention(config, index)
            attention.load_state_dict(layer.self_attn.state_dict())
            layer.self_attn = attention

    def prepare_inputs(self, inputs):
        return inputs

    def attention_window(self, layer):
        return layer.self_attn.sliding_window
