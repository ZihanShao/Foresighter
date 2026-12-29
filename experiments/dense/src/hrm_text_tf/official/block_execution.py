"""Execution-only activation retention and mixed-precision block boundaries."""

import torch


def retain_block(index, passes, *, skip_every=0, retain_two_thirds_k2=False):
    if retain_two_thirds_k2 and passes == 2:
        return index % 3 != 0
    return bool(skip_every and index % skip_every == 0)


def preserve_block_input_casts(forward, dtype):
    """Retain native FSDP block casts when communication moves to the root.

    Training blocks receive floating-point activations and RoPE tensors; other
    sequence metadata is integral. Cast outside compilation, as native FSDP does.
    """
    def cast_forward(x, **kwargs):
        cos_sin = kwargs.get("cos_sin")
        if cos_sin is not None:
            kwargs["cos_sin"] = tuple(t.to(dtype) for t in cos_sin)
        return forward(x.to(dtype), **kwargs)

    return cast_forward
