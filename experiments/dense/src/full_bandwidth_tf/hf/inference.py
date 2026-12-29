"""Adapt the reference FBW wrapper (including its depth-loop subclass) to Fused."""

from copy import deepcopy
from dataclasses import dataclass

import torch

from full_bandwidth_tf.inference import CoreOutput, FusedInference


@dataclass(frozen=True)
class ReferenceCache:
    past_key_values: object
    length: int


class ReferenceCore:
    def __init__(self, model):
        self.model = model

    def embed(self, ids):
        return self.model.token_embedding(ids)

    def feedback(self, states, embeddings):
        return self.model.feedback(states, embeddings)

    def run(self, inputs, cache=None):
        if self.model.training:
            raise ValueError("Fused inference requires model.eval()")
        old = 0 if cache is None else cache.length
        # HF DynamicCache can mutate in place. Copy before use to retain the
        # public immutable-state contract and isolate multiple-choice branches.
        # Native research adapters use append-only tensors and avoid this copy.
        past = None if cache is None else deepcopy(cache.past_key_values)
        positions = torch.arange(old, old + inputs.shape[1], device=inputs.device)
        hidden, logits, updated = self.model._run_backbone(
            inputs, position_ids=positions.expand(inputs.shape[0], -1),
            cache=past, use_cache=True,
        )
        if updated is None:
            raise ValueError("Reference backbone did not return a continuation cache")
        return CoreOutput(logits, hidden, ReferenceCache(updated, old + inputs.shape[1]))


def fused_pipeline(model):
    return FusedInference(ReferenceCore(model))
