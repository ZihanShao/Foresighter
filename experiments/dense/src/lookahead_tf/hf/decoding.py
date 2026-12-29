"""No-grad exact prompt processing and generation. No training loss or checkpoint path."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from lookahead_tf.policy import validate_mode

from .attention import AttentionPlan
from .state import LookaheadCache, LookaheadOutput, RealKVBank, resolve_metadata

if TYPE_CHECKING:
    from .model import LookaheadTransformer


@torch.no_grad()
def decode(
    model: LookaheadTransformer,
    input_ids: Tensor,
    *,
    cache: LookaheadCache | None = None,
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    segment_ids: Tensor | None = None,
    mode: str | None = None,
    readout_intervention: str = "none",
) -> LookaheadOutput:
    mode = validate_mode(model.lookahead_config.mode if mode is None else mode)
    if mode == "parallel":
        model.validate_execution_device(input_ids.device)
    if readout_intervention not in ("none", "draft", "blocks", "no_pseudo"):
        raise ValueError("unknown recurrent readout intervention")
    if readout_intervention == "blocks" and model.lookahead_config.refiner_variant != "R0":
        raise ValueError("block-only bypass is defined for R0 only")
    if mode == "vanilla" and readout_intervention != "none":
        raise ValueError("readout interventions require parallel mode")
    paired = model.lookahead_config.feedback_source == "refined_pseudo"
    if paired and (mode != "parallel" or readout_intervention != "none"):
        raise ValueError("Paired temporal feedback requires unmodified parallel readout")
    if cache is not None:
        if cache.feedback_source != model.lookahead_config.feedback_source:
            raise ValueError("Cannot switch feedback_source while reusing a computed cache")
        if paired and (cache.pseudo_state is None or cache.pseudo_state.shape != cache.refined_state.shape):
            raise ValueError("Paired temporal feedback requires a matching cached pseudo state")
        if cache.readout_intervention != readout_intervention:
            raise ValueError("cannot switch recurrent readout intervention with a computed cache")
        if cache.mode != mode:
            raise ValueError("cannot switch modes while reusing a computed cache")
        depth = getattr(model.backbone, "logical_depth", model.config.num_hidden_layers)
        if len(cache.key_values) != depth:
            raise ValueError("cache depth does not match the backbone")
    model.validate_refiner_cache(
        cache, active=mode == "parallel" and readout_intervention not in {"draft", "blocks"}
    )
    meta = resolve_metadata(input_ids, attention_mask, position_ids, segment_ids, cache)
    prefix_length = 0 if cache is None else cache.sequence_length
    embeddings = model.get_input_embeddings()(input_ids)
    previous = torch.zeros_like(embeddings[:, :1]) if cache is None else cache.refined_state
    previous_pseudo = (torch.zeros_like(previous) if cache is None else cache.pseudo_state) if paired else None
    real_key_values = None if cache is None else cache.key_values
    refiner_key_values = None if cache is None else cache.refiner_key_values
    states: list[Tensor] = []
    was_training = model.training
    model.eval()
    try:
        for index in range(input_ids.shape[1]):
            end = prefix_length + index + 1
            roots = torch.tensor([end - 1], device=input_ids.device)
            plan = AttentionPlan(meta.prefix(end), "sdpa_auto", roots)
            token = embeddings[:, index : index + 1]
            inputs = (
                token
                if mode == "vanilla"
                else torch.where(
                    meta.starts[:, end - 1, None, None], token,
                    model.feedback(previous, token, previous_pseudo=previous_pseudo)
                )
            )
            state, real_key_values = model.backbone.run_hidden(
                inputs, plan=plan, past_key_values=real_key_values, use_cache=True
            )
            if mode == "parallel" and readout_intervention != "draft":
                bank = RealKVBank(real_key_values)
                pseudo = model.pseudo_states(state, bank, plan)
                if readout_intervention == "blocks":
                    state, _ = model.auxiliary_fusion(state, pseudo)
                else:
                    state, _, refiner_key_values = model.refine(
                        state, pseudo, bank, plan,
                        remove_pseudo=readout_intervention == "no_pseudo",
                        past_refiner_key_values=refiner_key_values, use_cache=True,
                    )
            previous = torch.where(meta.valid[:, end - 1, None, None], state, previous)
            if paired:
                previous_pseudo = torch.where(meta.valid[:, end - 1, None, None], pseudo, previous_pseudo)
            states.append(state)
        hidden = torch.cat(states, 1)
        return LookaheadOutput(
            model.get_output_embeddings()(hidden),
            hidden,
            cache=LookaheadCache(
                key_values=real_key_values, refined_state=previous, metadata=meta, mode=mode,
                readout_intervention=readout_intervention, refiner_key_values=refiner_key_values,
                refiner_memory_only=model.lookahead_config.refiner_memory_only,
                pseudo_state=previous_pseudo,
                feedback_source=model.lookahead_config.feedback_source,
            ),
            pseudo_backend="sdpa_dispatch" if mode == "parallel" else None,
        )
    finally:
        model.train(was_training)


@torch.no_grad()
def generate(
    model: LookaheadTransformer,
    input_ids: Tensor,
    *,
    max_new_tokens: int,
    mode: str | None = None,
    readout_intervention: str = "none",
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    segment_ids: Tensor | None = None,
    temperature: float = 0.0,
    eos_token_id: int | None = None,
) -> Tensor:
    if max_new_tokens < 0 or temperature < 0:
        raise ValueError("max_new_tokens and temperature cannot be negative")
    if input_ids.ndim != 2 or min(input_ids.shape) < 1:
        raise ValueError("generation requires a nonempty [batch, sequence] prompt")
    if eos_token_id is not None and not 0 <= eos_token_id < model.config.vocab_size:
        raise ValueError("eos_token_id is outside the vocabulary")
    valid = (
        torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is None
        else attention_mask.bool()
    )
    if valid.shape != input_ids.shape or not valid.any(dim=1).all():
        raise ValueError("every generation prompt needs at least one unmasked token")
    if max_new_tokens == 0:
        return input_ids
    was_training = model.training
    model.eval()
    try:
        output = model.prefill(
            input_ids,
            attention_mask=valid,
            position_ids=position_ids,
            segment_ids=segment_ids,
            mode=mode,
            readout_intervention=readout_intervention,
        )
        last = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        last = last.masked_fill(~valid, -1).amax(dim=1)
        logits = output.logits[torch.arange(input_ids.shape[0], device=input_ids.device), last]
        generated = input_ids
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        for index in range(max_new_tokens):
            token = (
                logits.argmax(dim=-1, keepdim=True)
                if temperature == 0
                else torch.multinomial(torch.softmax(logits.float() / temperature, dim=-1), 1)
            )
            if eos_token_id is not None:
                token = torch.where(finished[:, None], eos_token_id, token)
                finished = finished | token.squeeze(1).eq(eos_token_id)
            generated = torch.cat((generated, token), dim=1)
            if index + 1 == max_new_tokens or finished.all():
                break
            output = model.decode(token, cache=output.cache, mode=mode,
                                  readout_intervention=readout_intervention)
            logits = output.logits[:, -1]
        return generated
    finally:
        model.train(was_training)
