"""Global L2 clipping for the official trainer's world-mesh FSDP2 gradients."""
import math

import torch
import torch.distributed as dist
from torch.distributed.tensor import DTensor, Replicate, Shard


def validate_max_grad_norm(value):
    if value is None or (type(value) in (int, float) and value == 0):
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError("max_grad_norm must be finite and positive, or null/0 to disable")
    return float(value)


@torch.no_grad()
def clip_global_grad_norm_(parameters, max_norm):
    """Count each global element once, including replicated gradients.

    Ordinary distributed tensors are treated as synchronized replicas (DDP).
    DTensors must use the full world mesh and contain only Shard/Replicate
    placements. The official launcher uses a one-dimensional world FSDP mesh.
    """
    maximum = validate_max_grad_norm(max_norm)
    if maximum is None:
        return {}
    parameters = list(parameters)
    if not parameters:
        raise ValueError("gradient clipping requires model parameters")
    distributed = dist.is_initialized()
    world = dist.get_world_size() if distributed else 1
    total = torch.zeros((), dtype=torch.float64, device=parameters[0].device)
    gradients = []
    for parameter in parameters:
        grad = parameter.grad
        if grad is None:
            continue
        replicas = world
        if isinstance(grad, DTensor):
            if grad.device_mesh.size() != world:
                raise ValueError("gradient clipping requires a full-world DTensor mesh")
            replicas = 1
            for dimension, placement in enumerate(grad.placements):
                if isinstance(placement, Replicate):
                    replicas *= grad.device_mesh.size(dimension)
                elif not isinstance(placement, Shard):
                    raise TypeError("gradient clipping requires resolved Shard/Replicate gradients")
            grad = grad.to_local()
        if grad.is_sparse:
            raise ValueError("official gradient clipping requires dense gradients")
        gradients.append(grad)
        total += grad.detach().double().square().sum() / replicas
    if distributed:
        dist.all_reduce(total)
    norm = total.sqrt()
    if not torch.isfinite(norm).item():
        raise FloatingPointError("nonfinite global gradient norm before optimizer step")
    scale = (maximum / (norm + 1e-6)).clamp(max=1.)
    for grad in gradients:
        grad.mul_(scale.to(dtype=grad.dtype))
    return {"train/grad_norm_before_clip": norm.item(),
            "train/grad_clip_scale": scale.item(),
            "train/grad_clip_max_norm": maximum}
