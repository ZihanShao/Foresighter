"""Existing Lookahead traversal with identical HRM blocks in all three roles."""

from functools import partial

import torch
from torch.utils.checkpoint import checkpoint

from lookahead_tf.hf.attention import attend
from lookahead_tf.hf.backbone import LookaheadPasses
from loop_transformer_backbones.hrm_text import HRMBackbone, HRMBlock
from loop_transformer_backbones.hrm_text.block import initialize


class LookaheadHRMBlock(HRMBlock):
    def forward(self, inputs, *, position_ids, attention_mask, segment_ids,
                past_key_value=None, use_cache=False):
        return super().forward(
            inputs, position_ids=position_ids,
            attention_operator=partial(attend, layout=attention_mask),
            past_key_value=past_key_value, use_cache=use_cache,
        )


class LookaheadHRMBackbone(LookaheadPasses, HRMBackbone):
    def __init__(self, config):
        super().__init__(config, layer_type=LookaheadHRMBlock)

    def attention_window(self, layer):
        return None

    @property
    def logical_depth(self):
        return self.config.backbone_forward_blocks


class LookaheadHRMCycleBackbone(LookaheadHRMBackbone):
    """Weight-tied HRM outer cycles, with root-local low-state initialization.

    The first l_layers physical modules are shared by all L invocations; the
    remaining h_layers modules form H. KV entries follow logical execution
    order, so pseudo invocation j reads real invocation j, without detaching.
    All invocations differentiate; this does not enable HRM's truncated BP.
    """

    def __init__(self, config):
        super().__init__(config)
        initial = torch.empty(config.hidden_size, dtype=torch.bfloat16)
        initialize(initial, 1.0)
        self.register_buffer("zL_init", initial, persistent=True)

    def compile_stacks(self, *, dynamic=False):
        if self.gradient_checkpointing:
            raise ValueError("compiled HRM stacks require recomputation off")
        options = {"emulate_precision_casts": True}
        self._compiled_low_stack = torch.compile(
            self._low_stack, fullgraph=True, dynamic=dynamic, options=options)
        self._compiled_high_stack = torch.compile(
            self._high_stack, fullgraph=True, dynamic=dynamic, options=options)

    def _stack(self, hidden, residual, positions, layout, banks, use_cache, start, end):
        hidden = hidden + residual
        cache = []
        for index in range(start, end):
            hidden, updated = self.layers[index](
                hidden, position_ids=positions, attention_mask=layout,
                segment_ids=None, use_cache=use_cache,
                past_key_value=None if banks is None else banks[index - start],
            )
            if use_cache:
                cache.append(updated)
        return self.norm(hidden), tuple(cache)

    def _low_stack(self, hidden, residual, positions, layout, banks, use_cache):
        return self._stack(hidden, residual, positions, layout, banks, use_cache,
                           0, self.config.l_layers)

    def _high_stack(self, hidden, residual, positions, layout, banks, use_cache):
        return self._stack(hidden, residual, positions, layout, banks, use_cache,
                           self.config.l_layers, len(self.layers))

    def low_initial_state(self, high, layout, metadata):
        """Start the low stack from zL_init, or carry the real branch's final low.

        A pseudo root t belongs to the same document as real root t, even though
        its hypothetical token has position t+1. Carry at every valid root,
        including terminal EOS targets; the following packed input slot must not
        supply an answer-end cue. Document isolation is enforced by attention.
        Inspecting the following real slot would also reset decoding queries at
        the end of a stored prefix by leaking future document/padding metadata.
        """
        fresh = self.zL_init.to(high.dtype).expand_as(high)
        if self.config.pseudo_low_source != "real_final":
            return fresh
        carried = getattr(self, "_real_low", None)
        if carried is None or carried.shape != high.shape:
            raise RuntimeError("real_final pseudo initialization requires matching real low state")
        keep = metadata.valid[:, layout.roots]
        return torch.where(keep.unsqueeze(-1), carried.to(high.dtype), fresh)

    def run_hidden(self, inputs_embeds, *, plan, kind="real", past_key_values=None,
                   use_cache=False):
        if kind not in ("real", "pseudo"):
            raise ValueError(f"Backbone traversal must be real or pseudo, got {kind!r}")
        if past_key_values is not None and len(past_key_values) != self.logical_depth:
            raise ValueError("HRM-cycle bank depth must match logical backbone depth")
        if kind == "real" and past_key_values is not None and torch.is_grad_enabled():
            raise RuntimeError("Real-cache continuation is inference-only; use model.decode")
        if kind == "pseudo" and past_key_values is None:
            raise ValueError("HRM-cycle pseudo traversal requires the real KV bank")
        high = self.prepare_inputs(inputs_embeds)
        layout = plan.get(kind)
        low = (self.zL_init.to(high.dtype).expand_as(high) if kind == "real"
               else self.low_initial_state(high, layout, plan.metadata))
        positions = plan.metadata.positions[:, layout.roots] + (kind == "pseudo")
        cache = []
        slot = 0

        def run_stack(hidden, residual, start, end):
            nonlocal slot
            compiled = getattr(self, "_compiled_low_stack" if start == 0
                               else "_compiled_high_stack", None)
            if compiled is not None:
                if self.gradient_checkpointing:
                    raise ValueError("compiled HRM stacks require recomputation off")
                banks = None if past_key_values is None else past_key_values[slot:slot + end - start]
                hidden, updated = compiled(hidden, residual, positions, layout, banks, use_cache)
                cache.extend(updated)
                slot += end - start
                return hidden
            hidden = hidden + residual
            for index in range(start, end):
                layer = self.layers[index]
                kwargs = {"position_ids": positions, "attention_mask": layout,
                              "segment_ids": None, "use_cache": use_cache,
                              "past_key_value": (None if past_key_values is None
                                              else past_key_values[slot])}
                if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                    hidden, updated = checkpoint(layer, hidden, use_reentrant=False, **kwargs)
                else:
                    hidden, updated = layer(hidden, **kwargs)
                if use_cache:
                    cache.append(updated)
                slot += 1
            # HRM's stack norm is parameter-free; apply it after every L/H call.
            return self.norm(hidden)

        for _ in range(self.config.h_cycles):
            for _ in range(self.config.l_cycles):
                low = run_stack(low, high, 0, self.config.l_layers)
            high = run_stack(high, low, self.config.l_layers, len(self.layers))
        # Scratch hand-off consumed by the following pseudo traversal; keeps the
        # real graph so the carry differentiates, and is never in the state dict.
        self._real_low = low if kind == "real" else None
        return high, tuple(cache) if use_cache else None


class HRMSelfRefiner(HRMBlock):
    """R0 memory-only refinement, with the exact same operators as H/L blocks."""

    def forward(self, state, *, position_ids, layout, past_key_value=None, use_cache=False):
        if layout.kind != "refiner":
            raise ValueError("HRM self-refiner requires causal refiner permissions")
        hidden, cache = super().forward(
            state, position_ids=position_ids,
            attention_operator=partial(attend, layout=layout),
            past_key_value=past_key_value, use_cache=use_cache,
        )
        return (hidden, cache) if use_cache else hidden


class HRMExternalRefiner(HRMBlock):
    """R0 reads a selected real bank, retaining HRM gates, norms and SwiGLU."""

    # The optional static K1 engine assumes every refiner owns an append cache.
    supports_preallocated_kv = False

    def __init__(self, config):
        super().__init__(config, external_kv=True)

    def forward(self, state, key_value, *, position_ids, layout):
        if layout.kind != "refiner":
            raise ValueError("HRM external refiner requires causal refiner permissions")
        hidden, _ = super().forward(
            state, position_ids=position_ids, external_key_value=key_value,
            attention_operator=partial(attend, layout=layout),
        )
        return hidden


class HRMLatentRefiner(HRMBlock):
    """R1 updates a root-local pair using shared HRM operators and real K/V.

    Local K/V are freshly projected from both evolving slots. The attention
    layout permits their bidirectional interaction without exposing another
    root's pair or a later real token. No persistent refiner cache is created.
    """

    supports_preallocated_kv = False

    def forward(self, state, key_value, *, position_ids, layout):
        if layout.kind != "latent_refiner":
            raise ValueError("HRM R1 requires root-local paired refiner permissions")

        def attention(query, key, value):
            return attend(query, torch.cat((key_value[0], key), dim=2),
                          torch.cat((key_value[1], value), dim=2), layout)

        hidden, _ = super().forward(
            state, position_ids=position_ids, attention_operator=attention,
        )
        return hidden
