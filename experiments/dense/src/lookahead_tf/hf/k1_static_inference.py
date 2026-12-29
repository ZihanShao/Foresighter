"""Optional K1 streaming inference with preallocated real/refiner KV storage.

Arithmetic, attention permissions and pseudo inputs match the immutable K1
reference. A step consumes its state; explicit forks copy the real prefix.
Blocks must explicitly support append cursors. Training never uses this policy.
"""
from dataclasses import dataclass

import torch

from loop_transformer_backbones.kv_cache import AppendKV

from .k1_inference import K1Inference
from .state import RealKVBank, SequenceMetadata, resolve_metadata


@dataclass
class StaticK1Cache:
    key_values: tuple[AppendKV, ...]
    refiner_key_values: tuple[AppendKV, ...] | None
    metadata: SequenceMetadata
    max_context: int
    version: int = 0

    @property
    def sequence_length(self):
        return self.metadata.length


@dataclass(frozen=True)
class StaticK1State:
    next_logits: torch.Tensor
    cache: StaticK1Cache
    length: int
    owner: object
    version: int


class StaticK1Inference(K1Inference):
    def __init__(self, model):
        super().__init__(model)
        if (getattr(model.config, "h_cycles", 1) != 1
                or getattr(model.config, "refiner_repeats", 1) != 1):
            raise ValueError("Repeated HRM/refiner execution requires immutable K1 caches")
        # External-bank refiners only read real K/V; they own no append cache.
        cached_blocks = (model.transformer_layers() if model.lookahead_config.refiner_memory
                         else model.backbone.layers)
        if not all(getattr(block, 'supports_preallocated_kv', False)
                   for block in cached_blocks):
            raise ValueError("Preallocated K1 KV requires compatible append-capable blocks")

    def capabilities(self):
        return super().capabilities() | {"immutable_cache": False, "cache_storage": "static",
                                        "consumes_state": True, "fork_copies_prefix": True}

    @torch.inference_mode()
    def prefill(self, prompt_ids, *, attention_mask=None, max_context=None):
        maximum = self.model.config.max_position_embeddings
        max_context = maximum if max_context is None else max_context
        if type(max_context) is not int or not 1 <= max_context <= maximum:
            raise ValueError("Static K1 context must fit the trained context")
        state = super().prefill(prompt_ids, attention_mask=attention_mask)
        lengths = state.cache.metadata.valid.long().sum(1)
        if (lengths > max_context).any():
            raise ValueError("Prompt exceeds static K1 context")
        # Right padding and masked steps create physical gaps. The shortest row
        # can consume max_context-min_length steps after the widest prefill.
        # Reserve one additional slot for temporary pseudo K/V.
        capacity = max_context + prompt_ids.shape[1] - int(lengths.min()) + 1
        cache = StaticK1Cache(
            tuple(AppendKV.from_prefix(pair, capacity) for pair in state.cache.key_values),
            (None if state.cache.refiner_key_values is None else
             tuple(AppendKV.from_prefix(pair, capacity) for pair in state.cache.refiner_key_values)),
            state.cache.metadata, max_context)
        return StaticK1State(state.next_logits, cache, state.length, self, cache.version)

    def _check(self, state):
        super()._check(state)
        if not isinstance(state, StaticK1State) or state.version != state.cache.version:
            raise ValueError("Static K1 state has already been consumed; fork before branching")

    @torch.inference_mode()
    def step(self, token_ids, state, *, attention_mask=None):
        self._check(state)
        self._validate(token_ids)
        if token_ids.shape != (state.next_logits.shape[0], 1):
            raise ValueError("Consume exactly one real token per batch row in step")
        valid = self._valid(token_ids, attention_mask)
        cache = state.cache
        lengths = cache.metadata.valid.long().sum(1)
        maximum = min(cache.max_context, self.model.config.max_position_embeddings)
        if (valid[:, 0] & (lengths >= maximum)).any():
            raise ValueError("K1 continuation exceeds static context")
        # Validate all capacity before any append; leave a slot for pseudo K/V.
        if any(pair.length + 2 > pair.key.shape[2]
               for pair in cache.key_values + (cache.refiner_key_values or ())):
            raise ValueError("Static K1 capacity exceeded")
        metadata = resolve_metadata(token_ids, attention_mask=valid, cache=cache)
        root = torch.tensor([state.length], device=token_ids.device)
        plan = self._plan(metadata, root)
        # Invalidates the consumed state even if a later operator fails.
        cache.version += 1
        tentative, banks = self.model.backbone.run_hidden(
            self.model.get_input_embeddings()(token_ids), plan=plan,
            past_key_values=cache.key_values, use_cache=True)
        # pseudo_states renews temporary append cursors for every candidate;
        # each sees the same real prefix and reuses the one reserved scratch slot.
        real = RealKVBank(banks)
        pseudo = self.model.pseudo_states(tentative, real, plan)
        # Keep append cursors for pseudo scratch traversals, but expose only
        # the valid real prefix to stateless external-bank readers.
        refinement_bank = (real if cache.refiner_key_values is not None else
                           RealKVBank(tuple((pair.key[:, :, :pair.length],
                                             pair.value[:, :, :pair.length])
                                            for pair in banks)))
        hidden, _, refiner_banks = self.model.refine(
            tentative, pseudo, refinement_bank, plan, use_cache=True,
            past_refiner_key_values=cache.refiner_key_values)
        cache.metadata = metadata
        cache.key_values, cache.refiner_key_values = banks, refiner_banks
        logits = self.model.get_output_embeddings()(hidden[:, -1:])[:, -1].clone()
        return StaticK1State(logits, cache, metadata.length, self, cache.version)

    @torch.inference_mode()
    def fork(self, state):
        self._check(state)
        cache = StaticK1Cache(tuple(pair.fork() for pair in state.cache.key_values),
                              (None if state.cache.refiner_key_values is None else
                               tuple(pair.fork() for pair in state.cache.refiner_key_values)),
                              state.cache.metadata, state.cache.max_context)
        return StaticK1State(state.next_logits.clone(), cache, state.length, self, cache.version)
