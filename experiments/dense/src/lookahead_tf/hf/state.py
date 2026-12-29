"""Tensor contracts shared by training, attention and no-grad decoding.

B = batch, T = physical storage length (including padding), D = hidden width.
These objects register no parameters. Training tensors remain attached to autograd.
"""

from dataclasses import dataclass, fields

import torch
from torch import Tensor

LayerKV = tuple[Tensor, Tensor]  # Each tensor: [B, H_kv, T, head_dim].
KVCache = tuple[LayerKV, ...]  # One pair per physical backbone layer.


@dataclass(frozen=True)
class SequenceMetadata:
    """All fields are [B, T]; storage slots, RoPE positions and token ranks differ.

    segments are caller IDs; documents identify contiguous runs even if IDs repeat.
    predecessors are physical slots of the previous valid token (-1 if absent).
    starts marks the first valid token of each document, not the first pass index.
    """

    valid: Tensor
    segments: Tensor
    documents: Tensor
    positions: Tensor
    starts: Tensor
    ranks: Tensor
    predecessors: Tensor

    @property
    def length(self) -> int:
        return self.valid.shape[1]

    def prefix(self, length: int) -> "SequenceMetadata":
        if not 1 <= length <= self.length:
            raise ValueError(f"prefix length must be in [1, {self.length}], got {length}")
        return SequenceMetadata(
            valid=self.valid[:, :length],
            segments=self.segments[:, :length],
            documents=self.documents[:, :length],
            positions=self.positions[:, :length],
            starts=self.starts[:, :length],
            ranks=self.ranks[:, :length],
            predecessors=self.predecessors[:, :length],
        )

    def repeat_batch(self, repeats: int) -> "SequenceMetadata":
        """Give each batch row adjacent independent candidate rows."""
        return SequenceMetadata(**{
            item.name: getattr(self, item.name).repeat_interleave(repeats, dim=0)
            for item in fields(self)
        })

    def shift(self, hidden: Tensor) -> Tensor:
        """Previous valid state within each document; never shift across padding or starts."""
        index = self.predecessors.clamp_min(0).unsqueeze(-1).expand_as(hidden)
        previous = hidden.gather(1, index)
        return previous.masked_fill((self.starts | ~self.valid).unsqueeze(-1), 0)


@dataclass(frozen=True)
class RealKVBank:
    """One collection per complete real pass. No mutation, append, or implicit detach."""

    layers: KVCache


@dataclass(frozen=True)
class LookaheadCache:
    """Persistent decoding state, produced only by no-grad inference APIs."""

    key_values: KVCache
    refined_state: Tensor  # [B, 1, D], latest valid real token's refined state.
    metadata: SequenceMetadata
    mode: str
    readout_intervention: str = "none"
    # Optional R0 memory, one input-derived K/V pair per refiner block.
    refiner_key_values: KVCache | None = None
    refiner_memory_only: bool = False
    # Latest root-local pseudo backbone output, not hypothetical K/V or R1 b^3.
    pseudo_state: Tensor | None = None
    feedback_source: str = "refined"

    @property
    def sequence_length(self) -> int:
        return self.metadata.length


@dataclass
class PassOutput:
    """One full cycle: H, H', Z are [B, T, D]; correction_rms is [B, T].

    Retaining this object retains its differentiable states/banks. Full snapshots
    are returned to callers only with output_intermediate_states=True.
    """

    hidden_states: Tensor
    tentative_states: Tensor
    pseudo_states: Tensor
    real_bank: RealKVBank
    correction_rms: Tensor
    # R1 b^3, after all refiner blocks. Not the pre-refiner pseudo_states z.
    refined_pseudo_states: Tensor | None = None
    # Optional A2 projection shared with draft CE within this pass only.
    draft_logits: Tensor | None = None


@dataclass
class LookaheadOutput:
    """Shared forward/decoding result; optional fields describe the executed path.

    logits and hidden_states are always from the final pass (or decoded tokens).
    pass_losses are *unweighted* CE means; ntp_loss is the weighted K-pass CE.
    loss_sum includes weighted z-loss; token_count counts targets once, not K times.
    Per-token loss terms have length T for aligned labels and T-1 for unshifted labels.
    R1 final-pair loss can add CE on b^3; pass_losses/ntp_loss remain first-slot CE.
    No labels means no loss fields. Only decoding produces a persistent cache.
    """

    logits: Tensor
    hidden_states: Tensor
    loss: Tensor | None = None
    ntp_loss: Tensor | None = None
    z_loss: Tensor | None = None
    loss_sum: Tensor | None = None
    token_count: Tensor | None = None
    loss_per_token: Tensor | None = None
    z_loss_per_token: Tensor | None = None
    valid_targets: Tensor | None = None
    pass_losses: tuple[Tensor, ...] = ()
    pass_loss_per_token: tuple[Tensor, ...] = ()
    passes: tuple[PassOutput, ...] = ()
    auxiliary_rms: Tensor | None = None
    pseudo_backend: str | None = None
    cache: LookaheadCache | None = None
    # Training-only future CE, normalized by its own valid count. Weighted
    # per-token contributions sum against token_count; ordinary CE is unchanged.
    future_loss: Tensor | None = None
    future_loss_per_token: Tensor | None = None
    draft_loss: Tensor | None = None
    draft_loss_per_token: Tensor | None = None
    # D/P aggregates above weight these per-pass token means. For "fbw" the
    # weights are raw primary weights; grid normalization scales both equally.
    # The default scope contains only the final pass with weight one.
    auxiliary_pass_indices: tuple[int, ...] = ()
    auxiliary_pass_weights: tuple[float, ...] = ()
    draft_pass_losses: tuple[Tensor, ...] = ()
    future_pass_losses: tuple[Tensor, ...] = ()
    # R1 final-slot CE. Scalar excludes lambda but includes outer pass weights.
    # Per-token contribution includes lambda and outer weights, scaled to NTP count.
    refined_future_loss: Tensor | None = None
    refined_future_loss_per_token: Tensor | None = None
    refined_future_pass_losses: tuple[Tensor, ...] = ()
    refined_future_pass_loss_per_token: tuple[Tensor, ...] = ()
    # R2 final expanded-context visible/latent supervision. The primary logits
    # use first-latent readout at thinking roots; visible_logits supplies NTP CE.
    visible_logits: Tensor | None = None
    latent_loss_sum: Tensor | None = None
    latent_token_count: Tensor | None = None
    latent_loss_contribution: Tensor | None = None
    diagnostics: dict | None = None


def resolve_metadata(
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    position_ids: Tensor | None = None,
    segment_ids: Tensor | None = None,
    cache: LookaheadCache | None = None,
) -> SequenceMetadata:
    """Vectorized boundary resolution, once per batch, independent of pass and kernel.

    External segment IDs identify contiguous document runs, not reusable documents.
    RoPE coordinates, physical storage slots, and valid-token ranks are independent.
    """
    if input_ids.ndim != 2 or min(input_ids.shape) < 1:
        raise ValueError("input_ids must be a nonempty [batch, sequence] tensor")
    batch, length = input_ids.shape
    old = 0 if cache is None else cache.sequence_length
    if cache is not None and cache.metadata.valid.shape[0] != batch:
        raise ValueError("cache batch size does not match input_ids")
    valid = torch.ones_like(input_ids, dtype=torch.bool)
    if attention_mask is not None:
        if attention_mask.shape == (batch, length):
            valid = attention_mask.bool()
        elif cache is not None and attention_mask.shape == (batch, old + length):
            if not torch.equal(attention_mask[:, :old].bool(), cache.metadata.valid):
                raise ValueError("attention_mask cannot change an already computed prefix")
            valid = attention_mask[:, old:].bool()
        else:
            raise ValueError("attention_mask must cover the new tokens or the full cached sequence")
    if position_ids is not None and (
        position_ids.shape != input_ids.shape
        or position_ids.dtype not in (torch.int32, torch.int64)
        or (position_ids < 0).any()
    ):
        raise ValueError("position_ids must be nonnegative integers matching input_ids")
    if segment_ids is not None and (
        segment_ids.shape != input_ids.shape or segment_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("segment_ids must be integers matching input_ids")
    segments = torch.zeros_like(input_ids) if segment_ids is None else segment_ids
    if cache is not None:
        prior = cache.metadata
        last = torch.where(prior.valid, torch.arange(old, device=input_ids.device), -1)
        last = last.amax(1).clamp_min(0)
        if segment_ids is None:
            segments = prior.segments.gather(1, last[:, None]).expand(batch, length)
        valid = torch.cat((prior.valid, valid), 1)
        segments = torch.cat((prior.segments, segments), 1)
    slots = torch.arange(old + length, device=input_ids.device).expand(batch, -1)
    latest = torch.where(valid, slots, -1).cummax(1).values
    predecessors = torch.cat((torch.full_like(latest[:, :1], -1), latest[:, :-1]), 1)
    previous_segments = segments.gather(1, predecessors.clamp_min(0))
    starts = valid & ((predecessors < 0) | segments.ne(previous_segments))
    documents = (starts.long().cumsum(1) - 1).clamp_min(0)
    ranks = valid.long().cumsum(1)
    start_rank = torch.where(starts, ranks - 1, 0).cummax(1).values
    positions = (ranks - 1 - start_rank).clamp_min(0)
    if cache is not None:
        # Continue explicit cached RoPE coordinates until the next document start.
        offset = prior.positions.gather(1, last[:, None]) - positions.gather(1, last[:, None])
        same_document = documents[:, old:].eq(documents.gather(1, last[:, None]))
        same_document = same_document & prior.valid.any(dim=1, keepdim=True)
        new_positions = positions[:, old:] + offset * same_document
        new_positions = new_positions.clamp_min(0) if position_ids is None else position_ids
        positions = torch.cat((prior.positions, new_positions), 1)
    elif position_ids is not None:
        positions = position_ids
    return SequenceMetadata(
        valid=valid,
        segments=segments,
        documents=documents,
        positions=positions,
        starts=starts,
        ranks=ranks,
        predecessors=predecessors,
    )
