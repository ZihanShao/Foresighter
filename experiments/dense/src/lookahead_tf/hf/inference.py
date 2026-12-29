"""Look-ahead core for the composable full-bandwidth Fused policy."""

import torch

from full_bandwidth_tf.inference import CoreOutput, FusedInference

from .attention import AttentionPlan
from .state import LookaheadCache, RealKVBank, resolve_metadata


class LookaheadInferenceCore:
    def __init__(self, model):
        if model.lookahead_config.mode != "parallel":
            raise ValueError("Fused Look-ahead requires the full-bandwidth parallel architecture")
        self.model = model

    def embed(self, ids):
        return self.model.get_input_embeddings()(ids)

    def feedback(self, states, embeddings):
        return self.model.feedback_from_states(states, embeddings)

    def run(self, inputs, cache=None):
        model = self.model
        if model.training:
            raise ValueError("Fused inference requires model.eval()")
        model.validate_execution_device(inputs.device)
        if cache is not None and (cache.mode != "parallel" or cache.readout_intervention != "none"):
            raise ValueError("Fused Look-ahead requires an unmodified parallel cache")
        if cache is not None and cache.feedback_source != model.lookahead_config.feedback_source:
            raise ValueError("Cannot switch feedback_source while reusing a computed cache")
        model.validate_refiner_cache(cache)
        ids = torch.zeros(inputs.shape[:2], dtype=torch.long, device=inputs.device)
        meta = resolve_metadata(ids, cache=cache)
        old = 0 if cache is None else cache.sequence_length
        roots = torch.arange(old, meta.length, device=inputs.device)
        plan = AttentionPlan(meta, model.lookahead_config.attention_backend, roots)
        tentative, banks = model.backbone.run_hidden(
            inputs, plan=plan, past_key_values=None if cache is None else cache.key_values,
            use_cache=True,
        )
        real_bank = RealKVBank(banks)
        pseudo = model.pseudo_states(tentative, real_bank, plan)
        hidden, _, refiner_banks = model.refine(
            tentative, pseudo, real_bank, plan, use_cache=True,
            past_refiner_key_values=None if cache is None else cache.refiner_key_values,
        )
        # Both R0 and R1 emit their next-token state here. Pseudo keys/values and
        # R1's hypothetical second slot never become real-prefix cache entries.
        updated = LookaheadCache(banks, hidden[:, -1:].clone(), meta, "parallel",
                                 refiner_key_values=refiner_banks,
                                 refiner_memory_only=model.lookahead_config.refiner_memory_only,
                                 pseudo_state=(pseudo[:, -1:].clone()
                                               if model.lookahead_config.feedback_source == "refined_pseudo" else None),
                                 feedback_source=model.lookahead_config.feedback_source)
        return CoreOutput(model.get_output_embeddings()(hidden),
                          model.pack_feedback_states(hidden, pseudo), updated, hidden_states=hidden)


def fused_pipeline(model):
    return FusedInference(LookaheadInferenceCore(model))
