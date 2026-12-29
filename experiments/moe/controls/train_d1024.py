#!/usr/bin/env python3
"""Marin MoE baseline and shared-KV training. Both use the original schedule and data order.

The runner reads a local cache and resumes from checkpoints in the run directory.
Use a different run directory for each model.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import timedelta

# Both sets of trainers use the same optimizer recipe and GPU utilities.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

ARM_KV = {"v": None, "l-kv": "reuse_first"}


def _skip_core_dumps() -> None:
    # The node pipes core dumps to core_capturer.py; dumping a crashed trainer's tens of GB stalls its ~2,000 threads
    # for minutes and the cluster kills the container. For a piped core_pattern the
    # kernel ignores RLIMIT_CORE except the value 1, which makes it skip the dump.
    import resource

    _, hard = resource.getrlimit(resource.RLIMIT_CORE)
    if hard == resource.RLIM_INFINITY or hard >= 1:
        resource.setrlimit(resource.RLIMIT_CORE, (1, hard))


def _exit_after_success(num_processes: int, process_id: int) -> None:
    """Leave without interpreter teardown once training returned: XLA and JAX's distributed client can abort in their
    destructors (rc 134 after a completed, checkpointed phase; with several processes the coordination service's task
    watcher throws when a peer's service goes away first). All processes meet first and the coordinator leaves last."""
    if num_processes > 1:
        from jax.experimental import multihost_utils

        multihost_utils.sync_global_devices("t6_train_exit")
        if process_id == 0:
            time.sleep(10)
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--shape", choices=("d768", "d1024"), default="d1024")
    ap.add_argument("--flavor", choices=("fsdp", "ep8"), default="fsdp")
    ap.add_argument("--layers", type=int, default=None, help="default: the shape's own")
    ap.add_argument("--batch", type=int, default=None, help="global sequences per step (default: the rung's)")
    ap.add_argument("--schedule-steps", type=int, default=None, help="learning-rate schedule length (default: the rung's)")
    ap.add_argument("--stop-step", type=int, required=True)
    ap.add_argument("--save-every", type=int, default=None, help="permanent checkpoint every N steps (final always saved)")
    ap.add_argument("--save-minutes", type=float, default=30.0, help="rolling temporary checkpoint interval")
    ap.add_argument("--data", choices=("synthetic", "local"), default="synthetic")
    ap.add_argument("--data-root", default=None, help="Local cache directory")
    ap.add_argument("--eval-root", default=None, help="Optional local validation cache")
    ap.add_argument("--eval-every", type=int, default=500, help="held-out eval interval in steps (also run at every stop step)")
    ap.add_argument("--eval-batch", type=int, default=256, help="held-out eval sequences per batch")
    ap.add_argument("--expert-axis", type=int, default=8, help="expert-parallel width for --flavor ep8 (GPUs per node)")
    ap.add_argument("--coordinator", default=None)
    ap.add_argument("--num-processes", type=int, default=1)
    ap.add_argument("--process-id", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=None, help="data order seed (default: derived from --seed)")
    ap.add_argument("--arm", choices=tuple(ARM_KV), default="v")
    ap.add_argument("--microbatches", type=int, default=1,
                    help="gradient accumulation over this many microbatches per step (microbatch.py; same global batch)")
    ap.add_argument("--preflight-only", action="store_true", help="Build the native recipe and parameter shapes on CPU; do not train")
    return ap


def validate_args(args) -> None:
    for name in ("stop_step", "batch", "schedule_steps", "microbatches", "num_processes", "expert_axis", "eval_batch", "eval_every", "layers", "save_every"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    if args.save_minutes <= 0:
        raise ValueError("--save-minutes must be positive")
    if not 0 <= args.process_id < args.num_processes:
        raise ValueError("--process-id must be in [0, --num-processes)")
    if args.num_processes > 1 and not args.coordinator:
        raise ValueError("--coordinator is required with --num-processes > 1")
    if args.schedule_steps and args.stop_step > args.schedule_steps:
        raise ValueError("--stop-step exceeds the learning-rate schedule")
    if args.batch and args.batch % args.microbatches:
        raise ValueError("--batch must divide evenly into --microbatches")


def main(argv=None) -> None:
    _skip_core_dumps()
    args = build_parser().parse_args(argv)
    validate_args(args)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)

    import jax
    if jax.__version__ != "0.11.1":
        raise SystemExit("This pinned training pipeline requires jax==0.11.1")
    import jmp
    from fray.cluster import ResourceConfig
    from levanter.checkpoint import CheckpointerConfig
    from levanter.data.text.datasets import LmDataConfig
    from levanter.distributed import DistributedConfig
    from levanter.tracker.json_logger import JsonLoggerConfig
    from levanter.trainer import TrainerConfig

    from experiments.grug.moe_hero_ep import train as grug_train
    from experiments.grug.moe_hero_ep.hero_recipe import HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE
    from moe_fusion.native.h800_compat import patch_checkpoint_write_copies_source, patch_single_device_newton_schulz, register_h800_for_pallas
    from moe_fusion.native.recipe import GC_INTERVAL, Z_LOSS_WEIGHT, local_input_config, ladder_schedule, model_config, optimizer_config

    model = model_config(shape=args.shape, layers=args.layers, flavor=args.flavor)
    rung_batch, rung_steps = ladder_schedule(model, args.shape)
    args.batch = args.batch or rung_batch
    args.schedule_steps = args.schedule_steps or rung_steps
    validate_args(args)
    optimizer = optimizer_config(model, num_train_steps=args.schedule_steps, batch_size=args.batch)
    if args.data == "local":
        if not args.data_root:
            raise SystemExit("--data local needs --data-root")
        data_config, manifest = local_input_config(args.data_root, seq_len=model.max_seq_len, eval_root=args.eval_root)
        needed = args.stop_step * args.batch * model.max_seq_len
        print(f"[train] data {args.data_root}: {len(manifest['units'])} caches, {manifest['total_docs']} docs, "
              f"{manifest['total_tokens']} tokens; run to step {args.stop_step} reads {needed} tokens", flush=True)
        if needed > manifest["total_tokens"]:
            raise SystemExit(f"data too small: {manifest['total_tokens']} tokens < {needed} needed by step {args.stop_step}")
        data_mode = grug_train.TrainingDataMode.MIXTURE
    else:
        if args.eval_root:
            raise SystemExit("--eval-root needs --data local")
        data_config = LmDataConfig(tokenizer=os.environ["MARIN_TOKENIZER_DIR"], components={})
        data_mode = grug_train.TrainingDataMode.SYNTHETIC
    eval_config = None
    if args.eval_root:
        eval_config = grug_train.GrugEvalConfig(
            eval_batch_size=args.eval_batch, steps_per_eval=args.eval_every, eval_current=True, eval_ema=False, compute_bpb=True
        )
    master_mode = grug_train.MasterParamMode.DEVICE
    distributed = DistributedConfig()
    if args.num_processes > 1:
        if not args.coordinator:
            raise SystemExit("--coordinator is required with --num-processes > 1")
        distributed = DistributedConfig(
            coordinator_address=args.coordinator, num_processes=args.num_processes, process_id=args.process_id
        )
    ckpt = os.path.join(args.run_dir, "checkpoints")
    trainer = TrainerConfig(
        id=args.run_id,
        seed=args.seed,
        train_batch_size=args.batch,
        num_train_steps=args.schedule_steps,
        mp=jmp.get_policy(HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE[master_mode]),
        tracker=JsonLoggerConfig(),
        use_explicit_mesh_axes=True,
        require_accelerator=True,
        allow_nondivisible_batch_size=False,
        log_dir=os.path.join(args.run_dir, "logs"),
        distributed=distributed,
        checkpointer=CheckpointerConfig(
            base_path=ckpt,
            temporary_base_path=os.path.join(args.run_dir, "checkpoints_tmp"),
            save_interval=timedelta(minutes=args.save_minutes),
            keep=[{"every": args.save_every}] if args.save_every else None,
            append_run_id_to_base_path=False,
            delete_old_temp_checkpoints=True,
            keep_last_temporary_checkpoints=1,
        ),
    )
    grug_trainer = grug_train.GrugTrainerConfig(
        trainer=trainer,
        log_every=1,
        gc_interval=GC_INTERVAL,
        z_loss_weight=Z_LOSS_WEIGHT,
        offload_opt_state=False,
        master_param_mode=master_mode,
        training_data_mode=data_mode,
        watch_mode=grug_train.WatchMode.INLINE,
        save_checkpoints=True,
        expert_axis_size=args.expert_axis if args.flavor == "ep8" else 1,
        replica_axis_size=None,
        data_seed=args.data_seed,
    )
    config = grug_train.GrugRunConfig(
        model=model,
        data=data_config,
        resources=ResourceConfig.with_gpu("H100", count=8),
        optimizer=optimizer,
        trainer=grug_trainer,
        eval=eval_config,
        stop_after_steps=args.stop_step,
    )
    if ARM_KV.get(args.arm) is not None:
        from moe_fusion.native import loop_model

        loop_model.install(traversals=2, kv=ARM_KV[args.arm])
    if args.microbatches > 1:
        from moe_fusion.native import microbatch

        microbatch.install(args.microbatches)
        print(f"[train] gradient accumulation over {args.microbatches} microbatches of {args.batch // args.microbatches} "
              f"sequences (global batch {args.batch})", flush=True)
    print(f"[train] run={args.run_id} arm={args.arm} shape={args.shape} flavor={args.flavor} layers={model.num_layers} batch={args.batch} "
          f"schedule={args.schedule_steps} stop={args.stop_step} save_every={args.save_every} data={args.data} seed={args.seed} "
          f"data_seed={args.data_seed} eval={args.eval_root and f'{args.eval_root} every {args.eval_every}'} "
          f"process={args.process_id}/{args.num_processes} coordinator={args.coordinator}", flush=True)
    print(f"[train] optimizer={optimizer}", flush=True)
    if args.preflight_only:
        import dataclasses
        import json
        import math
        from pathlib import Path
        import jax
        import numpy as np
        from jax.sharding import AxisType, Mesh, set_mesh

        # Shape-only construction verifies the installed arm and tied parameter tree.
        mesh = Mesh(np.asarray(jax.devices("cpu")[:1]).reshape((1,) * 5),
                    ("replica_dcn", "data", "expert", "context", "model"),
                    axis_types=(AxisType.Explicit,) * 5)
        with set_mesh(mesh):
            shapes = jax.eval_shape(lambda: grug_train.Transformer.init(model, key=jax.random.PRNGKey(args.seed)))
        receipt = {
            "status": "preflight_complete", "training_started": False,
            "arm": args.arm, "seed": args.seed, "data_seed": args.data_seed,
            "parameter_elements": sum(math.prod(x.shape) for x in jax.tree.leaves(shapes)),
            "model": dataclasses.asdict(model), "optimizer": dataclasses.asdict(optimizer),
            "batch": args.batch, "schedule_steps": args.schedule_steps, "stop_step": args.stop_step,
            "planned_input_tokens": args.stop_step * args.batch * model.max_seq_len,
            "microbatches": args.microbatches, "data": args.data, "data_root": args.data_root,
            "eval_root": args.eval_root, "num_processes": args.num_processes, "process_id": args.process_id,
            "checkpoint_root": ckpt, "log_root": trainer.log_dir,
            "jax_version": jax.__version__, "wandb": "disabled (native JSON tracker)",
        }
        path = Path(args.run_dir) / f"preflight.node{args.process_id}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(receipt, indent=2, default=str) + "\n")
        print(f"[train] preflight complete; training was not started; receipt={path}", flush=True)
        return
    grug_train._apply_hero_ep_runtime_defaults(
        inline_watch_enabled=trainer.watch.is_enabled,
        moe_implementation=model.moe_implementation,
        remat_mode=model.remat_mode,
        processes_per_task=1,
    )
    register_h800_for_pallas()
    patch_single_device_newton_schulz()
    patch_checkpoint_write_copies_source()
    t0 = time.time()
    grug_train._run_grug_local(config)
    print(f"[train] done in {time.time() - t0:.1f}s stop_step={args.stop_step}", flush=True)
    _exit_after_success(args.num_processes, args.process_id)


if __name__ == "__main__":
    main()
