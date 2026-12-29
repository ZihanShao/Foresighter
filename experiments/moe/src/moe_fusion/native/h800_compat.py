"""Runtime shims so Marin's grug MoE hero runs on H800s without editing the shared Marin checkout or JAX.

- JAX's Pallas Triton lowering identifies the GPU by device-kind name and its table has "NVIDIA H100" / "H200"
  but not "NVIDIA H800" (same sm_90); it exposes `registry` for unlisted kinds.
- On a mesh whose axes all have size 1 (one GPU), MuonH's stacked Newton-Schulz keeps the parameter's named
  `model` / `data` specs on the contracted dimensions and JAX's explicit-sharding check rejects the einsum.
  Marin never runs that path (it reshards over the batch axes first). Replicating the stack before the same
  per-matrix iteration is a no-op for the data on one device.
- Checkpoints: with TensorStore 0.1.84 on the `file` kvstore, a write that may reference its source indefinitely
  (levanter's `can_reference_source_data_indefinitely=True`) commits successfully yet stores zeros for some 4-D
  arrays, e.g. the d1024 expert banks [layers, 384, 512, 512] fp32 and their MuonH momentum; 2-D / 3-D arrays of the
  same size are stored intact, and the same write with False is stored intact (glue/marin_d1024/repro_ckpt_zero.py).
  A resume then restores zero experts, which MuonH's norm-preserving step keeps at zero for the rest of the run.
"""
from __future__ import annotations

H800_KINDS = ("NVIDIA H800", "NVIDIA H800 PCIe")


def patch_checkpoint_write_copies_source() -> None:
    """Rebuild levanter's `_serialize_arrays` with `can_reference_source_data_indefinitely=False` (one call site)."""
    import inspect
    import textwrap

    import levanter.tensorstore_serialization as tss

    if getattr(tss._serialize_arrays, "_t6_copies_source", False):
        return
    src = textwrap.dedent(inspect.getsource(tss._serialize_arrays))
    old = "can_reference_source_data_indefinitely=True"
    if src.count(old) != 1:
        raise RuntimeError(f"levanter _serialize_arrays changed: expected one `{old}`, found {src.count(old)}")
    exec(compile(src.replace(old, "can_reference_source_data_indefinitely=False"), tss.__file__, "exec"), tss.__dict__)
    tss._serialize_arrays._t6_copies_source = True


def register_h800_for_pallas() -> None:
    from jax._src.pallas.triton import gpu_info

    for kind in H800_KINDS:
        gpu_info.registry.setdefault(
            kind, lambda: gpu_info.GpuInfo(gpu_version=None, arch_name="9.0", compute_capability=90)
        )


def patch_single_device_newton_schulz() -> None:
    import jax
    from jax.sharding import PartitionSpec as P

    from experiments.grug.moe_hero_ep import grugmuon_hero as gm

    def single_device(mesh) -> bool:
        return not mesh.empty and not gm._intra_rack_axes(mesh)

    def local(steps, eps, coefficient_type):
        return lambda m: gm._zeropower_via_newtonschulz_local(m, steps, eps, coefficient_type)

    orig_stack = gm._newtonschulz_padded_stack_sharded
    orig_4d = gm._newtonschulz_4d_distributed

    def stack(X, steps=5, eps=1e-7, coefficient_type="quintic", *, target_sharding=None):
        if not single_device(jax.sharding.get_abstract_mesh()):
            return orig_stack(X, steps, eps, coefficient_type, target_sharding=target_sharding)
        out = jax.vmap(local(steps, eps, coefficient_type))(jax.sharding.reshard(X, P(None, None, None)))
        return jax.sharding.reshard(out, target_sharding) if target_sharding is not None else out

    def four_d(path, x, steps, eps, coefficient_type, use_syrk, target_sharding=None):
        if not single_device(jax.sharding.get_abstract_mesh()):
            return orig_4d(path, x, steps, eps, coefficient_type, use_syrk, target_sharding=target_sharding)
        out = jax.vmap(jax.vmap(local(steps, eps, coefficient_type)))(jax.sharding.reshard(x, P(None, None, None, None)))
        return jax.sharding.reshard(out, target_sharding) if target_sharding is not None else out

    gm._newtonschulz_padded_stack_sharded = stack
    gm._newtonschulz_4d_distributed = four_d
