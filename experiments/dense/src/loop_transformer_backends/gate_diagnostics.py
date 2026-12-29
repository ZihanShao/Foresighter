"""Detached, bounded-memory gate distributions, pooled before quantiles."""
import math
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist

_COLLECTOR = ContextVar("gate_collector", default=None)
_SCOPE = ContextVar("gate_scope", default=None)
BINS = 1024


@contextmanager
def gate_scope(kind, pass_number, mask):
    """Only the named gate kind can record within this fusion site."""
    token = _SCOPE.set((kind, pass_number, mask))
    try:
        yield
    finally:
        _SCOPE.reset(token)


@torch.compiler.disable
def record_gate(kind, coefficients):
    """Record a gate at an allowed site; shared modules may accept multiple kinds."""
    collector, scope = _COLLECTOR.get(), _SCOPE.get()
    kinds = (kind,) if isinstance(kind, str) else kind
    if collector is not None and scope is not None and scope[0] in kinds:
        collector.add(f"train/gates/{scope[0]}/pass_{scope[1]}", coefficients, scope[2])


@contextmanager
def gate_subscope(kind):
    """Name a nested fusion site, retaining the current pass and validity mask."""
    scope = _SCOPE.get()
    if scope is None:
        yield
    else:
        with gate_scope(kind, scope[1], scope[2]):
            yield


class GateStatistics:
    """Finite min/max/mean/population std; histogram percentiles have <= 1/1024 error.

    Counts cover scalar channels at positions where fusion is actually used.
    Nonfinite values are counted separately. No activations or graph are retained.
    """
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.values = {}

    @contextmanager
    def capture(self):
        token = _COLLECTOR.set(self if self.enabled else None)
        try:
            yield self
        finally:
            _COLLECTOR.reset(token)

    @torch.no_grad()
    def add(self, key, coefficients, mask):
        values = coefficients.detach().float()
        if mask is not None:
            values = values[mask.bool()]
        values = values.flatten()
        finite = torch.isfinite(values)
        invalid = (~finite).sum().double()
        values = values[finite]
        histogram = torch.histc(values, bins=BINS, min=0., max=1.).double()
        values64 = values.double()
        summary = torch.stack((values.new_tensor(values.numel(), dtype=torch.float64),
                               values64.sum(), invalid, values64.square().sum()))
        minimum = values.amin() if values.numel() else values.new_tensor(float("inf"))
        maximum = values.amax() if values.numel() else values.new_tensor(float("-inf"))
        if key in self.values:
            old = self.values[key]
            summary += old[0]
            histogram += old[1]
            minimum = torch.minimum(minimum, old[2])
            maximum = torch.maximum(maximum, old[3])
        self.values[key] = (summary, histogram, minimum, maximum)

    @torch.no_grad()
    def finish(self, group=None):
        """Call on every participating rank, even when it has no valid tokens."""
        if not self.enabled:
            return {}
        keys = sorted(self.values)
        distributed = dist.is_initialized()
        if distributed:
            rank_keys = [None] * dist.get_world_size(group)
            dist.all_gather_object(rank_keys, keys, group=group)
            keys = sorted(set().union(*map(set, rank_keys)))
        result = {}
        for key in keys:
            if key in self.values:
                summary, histogram, minimum, maximum = self.values[key]
            else:
                device = (torch.device("cuda", torch.cuda.current_device())
                          if dist.get_backend(group) == "nccl" else torch.device("cpu"))
                summary = torch.zeros(4, dtype=torch.float64, device=device)
                histogram = torch.zeros(BINS, dtype=torch.float64, device=device)
                minimum = torch.tensor(float("inf"), device=device)
                maximum = torch.tensor(float("-inf"), device=device)
            if distributed:
                for tensor in (summary, histogram):
                    dist.all_reduce(tensor, group=group)
                dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=group)
                dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
            count, total, invalid, squared_total = summary.tolist()
            result[f"{key}/count"] = count
            result[f"{key}/nonfinite_count"] = invalid
            if count:
                result.update({f"{key}/min": minimum.item(), f"{key}/max": maximum.item(),
                               f"{key}/mean": total / count,
                               f"{key}/std": math.sqrt(max(0., squared_total / count
                                                          - (total / count) ** 2))})
                cumulative = histogram.cumsum(0)
                for percentile in (10, 50, 90):
                    rank = max(1, math.ceil(count * percentile / 100))
                    index = torch.searchsorted(cumulative, cumulative.new_tensor(rank)).item()
                    result[f"{key}/p{percentile}"] = min(1., (index + .5) / BINS)
        self.values.clear()
        return result
