"""Full-bandwidth inference policy, independent of the architecture inside a step.

The core consumes embeddings and owns its cache/position/inner-loop semantics.
Fused performs two prompt traversals, then one feedback transition per real token.
These are inference-only objects; they add no parameters or checkpoint keys.
"""

from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Protocol

import torch
from torch import Tensor


@dataclass(frozen=True)
class CoreOutput:
    logits: Tensor
    feedback_states: Tensor
    cache: Any
    hidden_states: Tensor | None = None


class FeedbackCore(Protocol):
    def embed(self, ids: Tensor) -> Tensor: ...
    def feedback(self, states: Tensor, embeddings: Tensor) -> Tensor: ...
    def run(self, inputs: Tensor, cache: Any = None) -> CoreOutput: ...


@dataclass(frozen=True)
class DecodeState:
    next_logits: Tensor  # [batch, active vocabulary]
    feedback_state: Tensor  # [batch, 1, hidden]
    cache: Any
    length: int
    owner: Any


class FusedInference:
    """Immutable cache transitions: forks share prefixes but never mutate them.

    Inputs are nonempty, unpadded batches with one contiguous document per row.
    The benchmark runner uses single examples; padding/packing is not inferred.
    The owning model must already be in eval mode.
    """

    mode = "fused"

    def __init__(self, core: FeedbackCore):
        self.core = core

    def capabilities(self):
        return {"full_bandwidth": True, "policies": ("fused",),
                "fused_prefill_passes": 1, "immutable_cache": True}

    def _run(self, inputs, embeddings, cache=None):
        # Optional conditioning for cores that inject raw tokens inside depth
        # loops. Keep ordinary cores and their existing run contract unchanged.
        conditioned = getattr(self.core, "run_conditioned", None)
        if conditioned is not None:
            return conditioned(inputs, embeddings, cache)
        return self.core.run(inputs, cache)

    def _state(self, output, length):
        # Avoid retaining the entire prompt's vocabulary projection via a view.
        return DecodeState(output.logits[:, -1].clone(), output.feedback_states[:, -1:].clone(),
                           output.cache, length, self)

    @torch.inference_mode()
    def prefill(self, prompt_ids):
        if prompt_ids.ndim != 2 or min(prompt_ids.shape) < 1:
            raise ValueError("Fused prefill requires nonempty unpadded [batch, sequence] IDs")
        embeddings = self.core.embed(prompt_ids)
        first = self._run(embeddings, embeddings)
        shifted = torch.zeros_like(first.feedback_states)
        shifted[:, 1:] = first.feedback_states[:, :-1]
        fused = self.core.feedback(shifted, embeddings)
        inputs = torch.cat((embeddings[:, :1], fused[:, 1:]), dim=1)
        # The second prompt traversal starts with fresh caches. Never append the
        # prompt twice or keep the ordinary-prefill cache for continuation.
        del first, shifted, fused
        return self._state(self._run(inputs, embeddings), prompt_ids.shape[1])

    def _check(self, state):
        if state.owner is not self:
            raise ValueError("Decode state belongs to a different inference pipeline")

    @torch.inference_mode()
    def step(self, token_ids, state):
        self._check(state)
        if token_ids.shape != (state.next_logits.shape[0], 1):
            raise ValueError("Consume exactly one real token per batch row in step")
        embeddings = self.core.embed(token_ids)
        inputs = self.core.feedback(state.feedback_state, embeddings)
        return self._state(self._run(inputs, embeddings, state.cache), state.length + 1)

    def fork(self, state):
        self._check(state)
        # Cores append into new tensors or copy mutable third-party caches.
        return replace(state)

    @staticmethod
    def _batch_map(value, operation, argument):
        if isinstance(value, Tensor):
            return operation(value, argument)
        if is_dataclass(value):
            return replace(value, **{
                field.name: FusedInference._batch_map(
                    getattr(value, field.name), operation, argument
                ) for field in fields(value)
            })
        if isinstance(value, tuple):
            return tuple(FusedInference._batch_map(item, operation, argument) for item in value)
        if isinstance(value, list):
            return [FusedInference._batch_map(item, operation, argument) for item in value]
        if isinstance(value, dict):
            return {key: FusedInference._batch_map(item, operation, argument)
                    for key, item in value.items()}
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        raise TypeError(f"Unsupported cache value for fused batching: {type(value).__name__}")

    def repeat(self, state, repeats):
        """Repeat immutable batch rows so continuations can branch in parallel."""
        self._check(state)
        repeats = torch.as_tensor(repeats, device=state.next_logits.device, dtype=torch.long)
        if repeats.ndim != 1 or repeats.numel() != state.next_logits.shape[0] or (repeats < 1).any():
            raise ValueError("repeats must contain one positive count per state row")

        def operation(tensor, counts):
            return tensor.repeat_interleave(counts, dim=0)

        return DecodeState(
            operation(state.next_logits, repeats),
            operation(state.feedback_state, repeats),
            self._batch_map(state.cache, operation, repeats),
            state.length,
            self,
        )

    def select(self, state, indices):
        """Select immutable batch rows after shorter continuations finish."""
        self._check(state)
        indices = torch.as_tensor(indices, device=state.next_logits.device, dtype=torch.long)
        if indices.ndim != 1 or not indices.numel():
            raise ValueError("indices must select at least one state row")

        def operation(tensor, selected):
            return tensor.index_select(0, selected)

        return DecodeState(
            operation(state.next_logits, indices),
            operation(state.feedback_state, indices),
            self._batch_map(state.cache, operation, indices),
            state.length,
            self,
        )
