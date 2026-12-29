"""Redistribute pinned reference multipack bins without splitting documents.

The reference replica count controls sampling, initialization and the objective.
Physical replicas only control placement and FSDP sharding. No attention state
is exchanged between the ranks assigned to a reference bin.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


@dataclass(frozen=True)
class ReferenceLayout:
    reference_replicas: int
    world_size: int
    global_batch_tokens: int

    def __post_init__(self):
        if min(self.reference_replicas, self.world_size, self.global_batch_tokens) < 1:
            raise ValueError("reference replicas, world size and batch must be positive")
        if self.world_size % self.reference_replicas:
            raise ValueError("physical world size must be a multiple of reference replicas")
        if self.global_batch_tokens % self.reference_replicas:
            raise ValueError("global batch must divide reference replicas")

    @property
    def expansion(self):
        return self.world_size // self.reference_replicas

    @property
    def reference_capacity(self):
        return self.global_batch_tokens // self.reference_replicas

    def placement(self, rank):
        if not 0 <= rank < self.world_size:
            raise ValueError("rank outside physical world")
        return divmod(rank, self.expansion)

    def receipt(self):
        return dict(mode="whole_document", reference_replicas=self.reference_replicas,
                    physical_replicas=self.world_size, expansion=self.expansion,
                    reference_batch_tokens=self.reference_capacity,
                    padding="multiple_of_128" if self.expansion > 1 else "reference",
                    initialization="reference_fsdp_row_shards",
                    gradient_normalization="global_response_count/reference_replicas",
                    future_normalization="reference_bin_response_count/future_count")


def token_capacity(total, documents):
    # The pinned helper needs one extra slot for the cumulative-length sentinel.
    required = max(128, int(total), int(documents) + 1)
    return ((required + 127) // 128) * 128


@dataclass
class DocumentAssignment:
    indices: np.ndarray
    response_tokens: int
    future_tokens: int


class WholeDocumentSampler:
    def __init__(self, sampler, lengths, response_lengths, expansion, subrank):
        self.inner = sampler
        self.lengths = lengths
        self.response_lengths = response_lengths
        self.expansion = expansion
        self.subrank = subrank

    def iter(self):
        from multipack_sampler import lpt_with_result

        heap = np.zeros(self.expansion + 1, dtype=self.lengths.dtype)
        for indices in self.inner.iter():
            indices = np.asarray(indices, dtype=np.int64)
            responses = self.response_lengths[indices]
            if self.expansion == 1:
                local = indices
            else:
                positions = lpt_with_result(heap, self.lengths[indices],
                                            self.expansion, self.subrank)
                local = indices[np.asarray(positions, dtype=np.int64)]
            yield DocumentAssignment(local, int(responses.sum()),
                                     int(np.maximum(responses - 1, 0).sum()))


class WholeDocumentDataset(IterableDataset):
    """Reuse upstream token construction, with a reference sampler and local padding."""
    def __init__(self, base, layout, rank):
        super().__init__()
        self.base = base
        self.layout = layout
        self.reference_rank, self.subrank = layout.placement(rank)
        self.metadata = base.metadata

    @property
    def _epoch(self):
        return self.base._epoch

    @_epoch.setter
    def _epoch(self, value):
        self.base._epoch = value

    def _load_dataset_before_epoch_begin(self):
        self.base._load_dataset_before_epoch_begin()
        indices = self.base._data_indices
        self.lengths = indices.inst_len + indices.resp_len - 1
        self._sampler = WholeDocumentSampler(self.base._sampler, self.lengths,
                                             indices.resp_len, self.layout.expansion,
                                             self.subrank)

    def _load_batch(self, assignment):
        indices = assignment.indices
        total = int(self.lengths[indices].sum())
        capacity = (self.layout.reference_capacity if self.layout.expansion == 1 else
                    token_capacity(total, len(indices)))
        if len(indices):
            previous = self.base.config.batch_max_length
            self.base.config.batch_max_length = capacity
            try:
                batch, info = self.base._load_batch(indices)
            finally:
                self.base.config.batch_max_length = previous
        else:
            # Empty ranks still execute the same model/FSDP collectives.
            from models.flash_attention_prefixlm_v2 import compute_aux_seq_tensors_scalars

            # Generate the pinned helper's complete tensor/scalar schema using
            # a dummy sequence, then mark all its slots and labels inactive.
            tensors, info = compute_aux_seq_tensors_scalars(
                np.array([1], dtype=np.int32), np.array([0], dtype=np.int32), capacity)
            batch = {key: torch.from_numpy(value) for key, value in tensors.items()}
            batch.update(inputs=torch.zeros(capacity, dtype=torch.int32),
                         labels=torch.full((capacity,), -100, dtype=torch.int32),
                         position_ids=torch.zeros(capacity, dtype=torch.int32))
            batch["cu_seqlens"].zero_()
            info.update(total_seqlen=0, numseqs=0)
        info.update(reference_response_tokens=assignment.response_tokens,
                    reference_future_tokens=assignment.future_tokens,
                    reference_replicas=self.layout.reference_replicas,
                    reference_rank=self.reference_rank)
        return batch, info

    def __iter__(self):
        worker = get_worker_info()
        if worker is not None and worker.num_workers != 1:
            raise ValueError("official epoch state requires one loader worker")
        self._load_dataset_before_epoch_begin()
        for assignment in self._sampler.iter():
            yield self._load_batch(assignment)


def install_loader(official, layout):
    from dataset_new import V1Dataset, V1DatasetConfig

    def create(config, local_batch_size, drop_last_batch, rank, world_size):
        if world_size != layout.world_size or config.global_batch_size != layout.global_batch_tokens:
            raise ValueError("loader configuration differs from the reference layout")
        if not config.data.target_only:
            raise ValueError("Invalid reference supervision mask")
        reference_rank, _ = layout.placement(rank)
        base = V1Dataset(V1DatasetConfig(
            seed=config.seed, dataset_path=config.data.path, drop_last_batch=drop_last_batch,
            target_only=True, batch_max_length=layout.reference_capacity,
            rank=reference_rank, num_replicas=layout.reference_replicas))
        dataset = WholeDocumentDataset(base, layout, rank)
        return DataLoader(dataset, batch_size=None, num_workers=1, prefetch_factor=8,
                          pin_memory=True, persistent_workers=True), dataset.metadata

    official.create_dataloader = create


@torch.no_grad()
def reconstruct_reference_initialization(model, layout, rank):
    """Assemble the full parameters the reference FSDP ranks would have owned.

    Construct the model with seed + reference_rank before calling this. Default
    FSDP shards parameters along dimension zero using torch.chunk (ceil-sized
    stripes), including tensors whose rows do not divide the replica count.
    One physical leader retains each reference stripe; SUM assembles the exact
    reference parameter before the physical FSDP partition is applied.
    """
    if layout.expansion == 1:
        return
    reference_rank, subrank = layout.placement(rank)
    for parameter in model.parameters():
        if subrank:
            parameter.zero_()
        elif parameter.ndim == 0:
            if reference_rank:
                parameter.zero_()
        else:
            chunk = (parameter.shape[0] + layout.reference_replicas - 1) // layout.reference_replicas
            start = min(reference_rank * chunk, parameter.shape[0])
            end = min(start + chunk, parameter.shape[0])
            parameter[:start].zero_()
            parameter[end:].zero_()
        dist.all_reduce(parameter, op=dist.ReduceOp.SUM)
