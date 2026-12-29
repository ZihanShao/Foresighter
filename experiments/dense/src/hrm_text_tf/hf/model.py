"""HRM H/L recurrence with aligned targets."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from lookahead_tf.hf.attention import AttentionPlan, attend
from lookahead_tf.hf.losses import NextTokenTargets
from lookahead_tf.hf.state import resolve_metadata
from loop_transformer_backbones.hrm_text import HRMBlock, HRMRMSNorm
from loop_transformer_backbones.hrm_text.block import ScaledEmbedding, initialize


@dataclass
class HRMOutput:
    # DDP discovers autograd roots in dataclasses, but not SimpleNamespace.
    logits: torch.Tensor
    hidden_states: torch.Tensor
    loss_sum: torch.Tensor | None = None
    loss: torch.Tensor | None = None
    token_count: torch.Tensor | None = None
    final_ce: torch.Tensor | None = None


def aligned_targets(labels, metadata):
    # Labels are already shifted into prediction positions.
    # A following example is NOT evidence that this final EOS label is invalid.
    if labels is None or labels.shape != metadata.valid.shape:
        raise ValueError("comparison requires explicit aligned labels matching input_ids")
    valid = metadata.valid & labels.ne(-100)
    return NextTokenTargets(labels.masked_fill(~valid, -100), valid, labels.shape)


class HRMStack(nn.Module):
    def __init__(self, config, layers):
        super().__init__()
        self.layers = nn.ModuleList(HRMBlock(config) for _ in range(layers))
        self.norm = HRMRMSNorm(config.rms_norm_eps)
        self.gradient_checkpointing = config.gradient_checkpointing

    def forward(self, state, injection, *, plan):
        hidden = state + injection
        kwargs = dict(position_ids=plan.metadata.positions,
                      attention_operator=partial(attend, layout=plan.get("real")))
        for block in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden, _ = checkpoint(block, hidden, use_reentrant=False, **kwargs)
            else:
                hidden, _ = block(hidden, **kwargs)
        return self.norm(hidden)


class HRM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config.model
        self.comparison = replace(config.comparison)
        self.saved_config = config.to_dict()
        self.attention_backend = config.lookahead.attention_backend
        m, c = config.model, config.comparison
        self.embed_tokens = ScaledEmbedding(m.vocab_size, m.hidden_size)
        self.lm_head = nn.Linear(m.hidden_size, m.vocab_size, bias=False)
        initialize(self.embed_tokens.weight, m.hidden_size ** -0.5)
        initialize(self.lm_head.weight, m.hidden_size ** -0.5)
        self.H_level = HRMStack(m, c.h_layers)
        self.L_level = HRMStack(m, c.l_layers)
        initial = torch.empty(m.hidden_size, dtype=torch.bfloat16)
        initialize(initial, 1.0)
        self.register_buffer("zL_init", initial, persistent=True)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def transformer_layers(self):
        return (*self.H_level.layers, *self.L_level.layers)

    def validate_checkpoint_config(self, saved):
        validate_resume(self.saved_config, saved)

    def forward(self, input_ids, labels=None, *, attention_mask=None, position_ids=None,
                segment_ids=None, bp_steps=None, z_loss_coefficient=0.0):
        metadata = resolve_metadata(input_ids, attention_mask, position_ids, segment_ids)
        plan = AttentionPlan(metadata, self.attention_backend)
        c = self.comparison
        bp_steps = c.bp_max_steps if bp_steps is None else bp_steps
        if not 2 <= bp_steps <= c.h_cycles * (c.l_cycles + 1):
            raise ValueError("invalid HRM backprop step count")
        high_grad = min(c.h_cycles, bp_steps - 1)
        low_grad = bp_steps - high_grad
        high = self.embed_tokens(input_ids)
        low = self.zL_init.to(high.dtype).expand_as(high)
        # Preserve source ordering and gradient contexts, including the H-state
        # residual path across an L invocation that runs without gradients.
        for i in range(c.h_cycles):
            for k in range(i * c.l_cycles, (i + 1) * c.l_cycles):
                with torch.set_grad_enabled(torch.is_grad_enabled() and
                                            k >= c.h_cycles * c.l_cycles - low_grad):
                    low = self.L_level(low, high, plan=plan)
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= c.h_cycles - high_grad):
                high = self.H_level(high, low, plan=plan)
        logits = self.lm_head(high)
        if labels is None:
            return HRMOutput(logits=logits, hidden_states=high)
        targets = aligned_targets(labels, metadata)
        ce, z = targets.terms(logits, compute_z_loss=z_loss_coefficient != 0)
        count = targets.valid.sum()
        loss_sum = (ce + z_loss_coefficient * z).sum()
        return HRMOutput(logits=logits, hidden_states=high, loss_sum=loss_sum,
                         loss=loss_sum / count.clamp_min(1), token_count=count,
                         final_ce=ce.sum() / count.clamp_min(1))


def validate_resume(expected, saved):
    # aa083bb serialized the inherited full_bandwidth model_type. Only this
    # ownership label and absent layout defaults are migrated; all other fields stay exact.
    if isinstance(saved, dict):
        saved = dict(saved)
        # JSON serializes explicit bank-index tuples as lists.
        expected = dict(expected)
        for config in (saved, expected):
            if isinstance(config.get("lookahead"), dict):
                config["lookahead"] = dict(config["lookahead"])
                config["lookahead"].setdefault("feedback_source", "refined")
                for key, default in (("latent_horizon", 2), ("thinking_positions", 1),
                                     ("thinking_selection", "first_response")):
                    # These fields were absent before R2; historical R0/R1
                    # executions do not use them. Never migrate an R2 receipt.
                    if config["lookahead"].get("refiner_variant", "R0") != "R2":
                        config["lookahead"].setdefault(key, default)
                indices = config["lookahead"].get("cache_layer_indices")
                if indices is not None:
                    config["lookahead"]["cache_layer_indices"] = tuple(indices)
        for field in ("model", "hrm_reference_model"):
            if not isinstance(saved.get(field), dict):
                continue
            saved[field] = dict(saved[field])
            if saved[field].get("model_type") == "full_bandwidth":
                saved[field]["model_type"] = "hrm_text"
            # Missing fields mean the historical sequential layout, never a cycle.
            for key, default in (("backbone_layout", "sequential"), ("l_layers", 15),
                                 ("l_cycles", 3), ("h_layers", 18),
                                 ("h_cycles", 1), ("refiner_repeats", 1)):
                saved[field].setdefault(key, default)
    if not isinstance(saved, dict) or any(
        saved.get(key) != expected.get(key)
        for key in ("model", "comparison", "lookahead", "data", "hrm_reference_model")
    ):
        raise ValueError("causal_hrm_text model, objective, or data contract differs")
