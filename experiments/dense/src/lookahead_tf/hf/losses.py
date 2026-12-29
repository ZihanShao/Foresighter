"""Align targets once per batch; accumulate the report's weighted K-pass objective."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache

import torch
from torch import Tensor

from lookahead_tf.policy import feedback_pass_weights
from loop_transformer_backends.backbone_losses import vocabulary_loss_terms, z_loss_enabled

from .state import LookaheadOutput, SequenceMetadata


@lru_cache(maxsize=2)
def compiled_vocabulary_loss(*, dynamic=False):
    """Fuse vocabulary reductions/casts for adapters that explicitly opt in."""
    return torch.compile(vocabulary_loss_terms, fullgraph=True, dynamic=dynamic)


def future_token_terms(logits: Tensor, targets: NextTokenTargets, metadata: SequenceMetadata):
    """Use the next valid slot's NTP target, without crossing known boundaries.

    The final input slot has no successor. With aligned labels the penultimate
    pseudo slot may use the last externally supplied NTP target; with ordinary
    input labels the last two pseudo slots are unsupervised.
    """
    length = metadata.length
    slots = torch.arange(length, device=logits.device).expand_as(metadata.valid)
    following = torch.where(metadata.valid, slots, length)
    following = following.flip(1).cummin(1).values.flip(1)
    following = torch.cat((following[:, 1:], torch.full_like(following[:, :1], length)), 1)
    n = targets.targets.shape[1]
    if n == 0:
        return logits[..., 0] * 0, metadata.valid & False
    index = following.clamp_max(n - 1)
    valid = metadata.valid & following.lt(n) & targets.valid.gather(1, index)
    current_valid = torch.zeros_like(metadata.valid)
    current_valid[:, :n] = targets.valid
    valid &= current_valid
    valid &= metadata.documents.eq(metadata.documents.gather(1, following.clamp_max(length - 1)))
    shifted = targets.targets.gather(1, index).masked_fill(~valid, -100)
    ce, _ = targets.loss_operator(logits, shifted, compute_z_loss=False)
    return ce, valid


@dataclass(frozen=True)
class NextTokenTargets:
    """Fixed supervision shared by all passes; tensors are [B, T] or [B, T-1]."""

    targets: Tensor  # Invalid targets have already been replaced with -100.
    valid: Tensor
    input_shape: torch.Size
    loss_operator: Callable = field(default=vocabulary_loss_terms, repr=False, compare=False)

    def terms(self, logits: Tensor, *, compute_z_loss: bool = True) -> tuple[Tensor, Tensor]:
        if logits.ndim != 3 or logits.shape[:2] != self.input_shape:
            raise ValueError("logits must be [batch, input_length, vocabulary] for these targets")
        scores = logits[:, : self.targets.shape[1]]
        return self.loss_operator(scores, self.targets, compute_z_loss=compute_z_loss)



def align_targets(
    labels: Tensor,
    *,
    attention_mask: Tensor,
    document_ids: Tensor,
    labels_are_next_tokens: bool,
) -> NextTokenTargets:
    """Resolve label alignment without depending on logits, pass count or loss weights."""
    if labels.ndim != 2 or labels.shape != attention_mask.shape:
        raise ValueError("labels must match input_ids shape")
    if document_ids.shape != labels.shape:
        raise ValueError("document_ids must match labels shape")
    # The next valid physical slot determines a known document boundary in both
    # label formats. A padding hole is not an unknown/external sequence boundary.
    length = labels.shape[1]
    slots = torch.arange(length, device=labels.device).expand_as(labels)
    following = torch.where(attention_mask.bool(), slots, length)
    following = following.flip(1).cummin(1).values.flip(1)[:, 1:]
    index = following.clamp_max(length - 1)
    same_document = document_ids[:, :-1].eq(document_ids.gather(1, index))
    if labels_are_next_tokens:
        targets = labels
        valid = attention_mask.bool() & targets.ne(-100)
        # The final aligned target lies outside this input slice; the caller's
        # loss mask/ignore index must mark an external document boundary there.
        valid = valid.clone()
        known_boundary = following.lt(length) & ~same_document
        valid[:, :-1] &= ~known_boundary
    else:
        # Padding is storage, not a token: align to the next valid input even
        # when masked slots appear inside a document.
        targets = labels.gather(1, index)
        valid = targets.ne(-100) & attention_mask[:, :-1].bool() & following.lt(length)
        valid &= same_document
    return NextTokenTargets(targets.masked_fill(~valid, -100), valid, labels.shape)


def next_token_terms(
    logits: Tensor,
    labels: Tensor,
    *,
    attention_mask: Tensor,
    document_ids: Tensor,
    labels_are_next_tokens: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-pass convenience API; the K-pass path reuses aligned targets instead."""
    targets = align_targets(
        labels,
        attention_mask=attention_mask,
        document_ids=document_ids,
        labels_are_next_tokens=labels_are_next_tokens,
    )
    ce, z = targets.terms(logits)
    return ce, z, targets.valid


@dataclass
class PassLosses:
    """Differentiable sum of L1 + feedback_weight * mean(L2,...,LK).

    This owns supervision only: no modules, backward calls, distributed reductions
    or detached states. Inspect pass_means for unweighted per-pass CE.
    """

    targets: NextTokenTargets
    num_passes: int
    feedback_weight: float
    z_loss_coefficient: float
    pass_means: list[Tensor] = field(default_factory=list, init=False)
    pass_per_token: list[Tensor] = field(default_factory=list, init=False)
    weighted_ce: Tensor | None = field(default=None, init=False)
    weighted_z: Tensor | None = field(default=None, init=False)
    token_count: Tensor = field(init=False)
    refined_future_means: list[Tensor] = field(default_factory=list, init=False)
    refined_future_per_token: list[Tensor] = field(default_factory=list, init=False)
    weighted_refined_future: Tensor | None = field(default=None, init=False)
    refined_future_mean: Tensor | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.token_count = self.targets.valid.sum()

    def add(self, logits: Tensor, *, refined_future_logits: Tensor | None = None,
            metadata: SequenceMetadata | None = None, refined_future_weight: float = 0.0,
            reference_loss_counts: tuple[int, int] | None = None) -> None:
        pass_index = len(self.pass_means)
        if pass_index >= self.num_passes:
            raise RuntimeError(f"Expected {self.num_passes} supervised passes; got an extra pass")
        ce, z = self.targets.terms(
            logits, compute_z_loss=z_loss_enabled(self.z_loss_coefficient),
        )
        self.pass_means.append(ce.sum() / self.token_count.clamp_min(1))
        self.pass_per_token.append(ce.detach())
        weight = feedback_pass_weights(self.num_passes, self.feedback_weight)[pass_index]
        self.weighted_ce = (
            weight * ce if self.weighted_ce is None else self.weighted_ce + weight * ce
        )
        self.weighted_z = weight * z if self.weighted_z is None else self.weighted_z + weight * z

        if refined_future_logits is not None:
            if metadata is None or refined_future_weight <= 0:
                raise ValueError("Final second-slot logits require metadata and positive slot weight")
            future_ce, future_valid = future_token_terms(refined_future_logits, self.targets, metadata)
            future_count = future_valid.sum().clamp_min(1)
            scale = self.token_count / future_count
            if reference_loss_counts is not None:
                response_count, reference_future_count = reference_loss_counts
                scale = response_count / max(reference_future_count, 1)
            mean = future_ce.sum() * scale / self.token_count.clamp_min(1)
            self.refined_future_means.append(mean)
            # Backends reduce all per-token terms against the NTP token count.
            # Rescale so each slot retains its own valid-target denominator.
            scaled = (future_ce * scale)[:, :ce.shape[1]]
            self.refined_future_per_token.append(scaled.detach())
            contribution = weight * refined_future_weight * scaled
            self.weighted_refined_future = (contribution if self.weighted_refined_future is None
                                           else self.weighted_refined_future + contribution)
            self.refined_future_mean = (weight * mean if self.refined_future_mean is None
                                        else self.refined_future_mean + weight * mean)

    def attach(self, output: LookaheadOutput) -> None:
        """Populate only loss fields, after every expected pass has contributed."""
        if (
            len(self.pass_means) != self.num_passes
            or self.weighted_ce is None
            or self.weighted_z is None
        ):
            raise RuntimeError(
                f"Expected {self.num_passes} supervised passes, got {len(self.pass_means)}"
            )
        denominator = self.token_count.clamp_min(1)
        output.pass_losses = tuple(self.pass_means)
        output.pass_loss_per_token = tuple(self.pass_per_token)
        output.token_count = self.token_count
        output.valid_targets = self.targets.valid
        output.loss_per_token = self.weighted_ce
        output.z_loss_per_token = self.weighted_z
        output.ntp_loss = self.weighted_ce.sum() / denominator
        output.z_loss = self.weighted_z.sum() / denominator
        output.loss_sum = self.weighted_ce.sum() + self.z_loss_coefficient * self.weighted_z.sum()
        if output.future_loss_per_token is not None:
            output.loss_sum = output.loss_sum + output.future_loss_per_token.sum()
        if output.draft_loss_per_token is not None:
            output.loss_sum = output.loss_sum + output.draft_loss_per_token.sum()
        if self.weighted_refined_future is not None:
            if len(self.refined_future_means) != self.num_passes:
                raise RuntimeError("R1 final-pair objective requires both slots in every pass")
            output.refined_future_loss = self.refined_future_mean
            output.refined_future_loss_per_token = self.weighted_refined_future
            output.refined_future_pass_losses = tuple(self.refined_future_means)
            output.refined_future_pass_loss_per_token = tuple(self.refined_future_per_token)
            output.loss_sum = output.loss_sum + self.weighted_refined_future.sum()
        output.loss = output.loss_sum / denominator
