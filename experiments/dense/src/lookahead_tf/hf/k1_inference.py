"""Cached K1 inference on plain embeddings, matching the parallel training pass.

This policy has no outer feedback. Real/pseudo execution and refiner permissions
are unchanged. Caches are immutable and contain no persistent pseudo or R1 KV.
"""
from dataclasses import dataclass, replace

import torch

from .attention import AttentionPlan
from .state import KVCache, RealKVBank, SequenceMetadata, resolve_metadata


@dataclass(frozen=True)
class K1Cache:
    key_values: KVCache
    refiner_key_values: KVCache | None
    metadata: SequenceMetadata

    @property
    def sequence_length(self):
        return self.metadata.length


@dataclass(frozen=True)
class K1State:
    next_logits: torch.Tensor
    cache: K1Cache
    length: int
    owner: object


class K1Inference:
    """One plain-embedding prompt pass and one plain-embedding step per token.

    Inputs are nonempty [batch, sequence] rows, one document per row. Prefill
    accepts right padding; stopped rows can be masked during cached steps.
    Supports R0 self-only memory, external real-bank R0, or paired R1 refinement. The existing fused
    policy remains available separately for full-bandwidth feedback models.
    """

    mode = "k1"

    def __init__(self, model):
        policy = model.lookahead_config
        if policy.mode != "parallel" or policy.num_passes != 1:
            raise ValueError("Inference without outer feedback requires parallel K1")
        if (policy.refiner_variant not in {"R0", "R1"}
                or (policy.refiner_memory and not policy.refiner_memory_only)):
            raise ValueError("K1 cached inference requires R0 self-only/external-bank or paired R1 refinement")
        self.model = model

    def capabilities(self):
        return {"full_bandwidth": False, "policies": ("k1",),
                "prompt_traversals": 1, "outer_feedback": False,
                "immutable_cache": True, "right_padding": True}

    def _validate(self, ids):
        if self.model.training:
            raise ValueError("K1 inference requires model.eval()")
        if ids.ndim != 2 or min(ids.shape) < 1:
            raise ValueError("K1 inference requires nonempty [batch, sequence] IDs")
        self.model.validate_execution_device(ids.device)

    def _valid(self, ids, attention_mask):
        if attention_mask is None:
            return torch.ones_like(ids, dtype=torch.bool)
        if attention_mask.shape != ids.shape or attention_mask.device != ids.device:
            raise ValueError("K1 attention mask must match token IDs and device")
        return attention_mask.bool()

    def _plan(self, metadata, roots=None):
        # Generation changes prefix length on every step. Native SDPA preserves
        # the training permissions without specializing FlexAttention graphs
        # for each prompt shape, key stride and decoding root.
        backend = "sdpa" if metadata.valid.device.type == "cpu" else "sdpa_auto"
        return AttentionPlan(metadata, backend, roots)

    def _state(self, hidden, banks, refiner_banks, metadata, *, prefill=False):
        cache = K1Cache(banks, refiner_banks, metadata)
        if prefill:
            last = metadata.valid.long().sum(1) - 1
            hidden = hidden[torch.arange(hidden.shape[0], device=hidden.device), last][:, None]
        logits = self.model.get_output_embeddings()(hidden[:, -1:])[:, -1].clone()
        return K1State(logits, cache, metadata.length, self)

    @torch.inference_mode()
    def prefill(self, prompt_ids, *, attention_mask=None):
        self._validate(prompt_ids)
        valid = self._valid(prompt_ids, attention_mask)
        lengths = valid.long().sum(1)
        if (lengths == 0).any():
            raise ValueError("K1 prefill requires a nonempty document in every row")
        slots = torch.arange(prompt_ids.shape[1], device=prompt_ids.device)
        if not torch.equal(valid, slots[None] < lengths[:, None]):
            raise ValueError("K1 prefill supports right padding only")
        if (lengths > self.model.config.max_position_embeddings).any():
            raise ValueError("K1 prompt exceeds trained context")
        metadata = resolve_metadata(prompt_ids, attention_mask=valid)
        plan = self._plan(metadata)
        tentative, banks = self.model.backbone.run_hidden(
            self.model.get_input_embeddings()(prompt_ids), plan=plan, use_cache=True)
        real = RealKVBank(banks)
        pseudo = self.model.pseudo_states(tentative, real, plan)
        hidden, _, refiner_banks = self.model.refine(
            tentative, pseudo, real, plan, use_cache=True)
        return self._state(hidden, banks, refiner_banks, metadata, prefill=True)

    def _check(self, state):
        if state.owner is not self:
            raise ValueError("Decode state belongs to a different K1 pipeline")

    @torch.inference_mode()
    def step(self, token_ids, state, *, attention_mask=None):
        self._check(state)
        self._validate(token_ids)
        if token_ids.shape != (state.next_logits.shape[0], 1):
            raise ValueError("Consume exactly one real token per batch row in step")
        valid = self._valid(token_ids, attention_mask)
        lengths = state.cache.metadata.valid.long().sum(1)
        if (valid[:, 0] & (lengths >= self.model.config.max_position_embeddings)).any():
            raise ValueError("K1 continuation exceeds trained context")
        old = state.cache
        metadata = resolve_metadata(token_ids, attention_mask=valid, cache=old)
        root = torch.tensor([state.length], device=token_ids.device)
        plan = self._plan(metadata, root)
        tentative, banks = self.model.backbone.run_hidden(
            self.model.get_input_embeddings()(token_ids), plan=plan,
            past_key_values=old.key_values, use_cache=True)
        real = RealKVBank(banks)
        pseudo = self.model.pseudo_states(tentative, real, plan)
        hidden, _, refiner_banks = self.model.refine(
            tentative, pseudo, real, plan, use_cache=True,
            past_refiner_key_values=old.refiner_key_values)
        return self._state(hidden, banks, refiner_banks, metadata)

    def fork(self, state):
        self._check(state)
        return replace(state)
