"""Pack the official multipack sampler for virtual replicas.

Upstream sizes the sampler from ``num_replicas = world_size`` and
``batch_max_length = global_batch_size // world_size``, so the number of LPT bins
-- and therefore which documents end up in one optimizer update -- is a function
of the rank count. Splitting the pinned global batch across accumulation steps
would otherwise shrink that bin count, and an 8-rank run with 4 accumulation
steps would consume a different sequence of updates than the 32-rank run it is
meant to reproduce. The difference is not floating-point noise: it compounds,
because update k then covers a different slice of the token stream.

With ``accumulation`` steps the sampler is instead built for
``world * accumulation`` replicas, and every rank consumes ``accumulation`` of
those bins per update. The union over all ranks is then exactly one upstream
batch for ``world * accumulation`` replicas, so the documents, the packing and
their order are the ones the full-rank run would have used. Because each
document's contribution is independent of packing (per-document ``position_ids``
and a document-masked block mask), matching the update's document set is what
makes the two agree.

``accumulation = 1`` leaves the upstream sampler untouched, and only the sampler
is replaced here: ``batch_max_length`` still pads every micro-batch to the
per-rank token capacity and the LPT allocator itself stays upstream's.
"""
from __future__ import annotations


class _VirtualReplicaSampler:
    """Interleave the bins this rank owns into one stream of micro-batches.

    Every inner sampler walks the same global ``lengths`` with the same replica
    count, so they advance through allocate calls in lockstep and stop at the
    same one. Round-robin therefore emits shard 0..A-1 of one call before any
    bin of the next call, which is the grouping ``train.py`` turns into one
    optimizer update.
    """

    def __init__(self, samplers):
        self._samplers = samplers

    def iter(self):
        streams = [sampler.iter() for sampler in self._samplers]
        while True:
            for stream in streams:
                try:
                    yield next(stream)
                except StopIteration:
                    return

    def __getattr__(self, name):
        # Same guard as resume._OffsetBatchSampler: keep unpickling working.
        if name == "_samplers":
            raise AttributeError(name)
        return getattr(self._samplers[0], name)


def install(accumulation, world):
    """Pack ``dataset_new.V1Dataset`` for ``world * accumulation`` replicas.

    Returns the virtual replica count, or None when ``accumulation`` is 1 and
    upstream behaviour is left alone. Must run before any mid-epoch resume
    cursor is installed, which wraps whatever this leaves in ``_sampler``.
    """
    if accumulation == 1:
        return None
    if accumulation < 1:
        raise ValueError("accumulation must be a positive integer")
    from dataset_new import V1Dataset
    from multipack_sampler import MultipackDistributedBatchSampler

    replicas = world * accumulation
    original = V1Dataset._load_dataset_before_epoch_begin

    def begin(self):
        original(self)
        lengths = self._data_indices.inst_len + self._data_indices.resp_len - 1
        # Blocked shards: rank r owns replicas r*A .. r*A + A - 1, so the ranks
        # together cover every bin of one allocate call exactly once.
        self._sampler = _VirtualReplicaSampler([
            MultipackDistributedBatchSampler(
                lengths=lengths,
                batch_max_length=self.config.batch_max_length,
                drop_last_batch=self.config.drop_last_batch,
                rank=self.config.rank * accumulation + offset,
                num_replicas=replicas,
            )
            for offset in range(accumulation)
        ])

    V1Dataset._load_dataset_before_epoch_begin = begin
    return replicas
