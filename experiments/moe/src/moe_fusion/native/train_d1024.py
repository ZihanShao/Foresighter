#!/usr/bin/env python3
"""Marin MoE training with optional reuse of the previous forecast.

Use experiments/moe/train.py to select the single-stream, post-refinement paper model.
The native runner resumes from the latest checkpoint in the specified run directory.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from datetime import timedelta

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ARM_KV = {"v": None, "l-full": "own", "l-kv": "reuse_first"}
# (future CE weight, draft candidates): F-B3 = planning package independent_candidates_B3 (top-3 hard candidates).
FORESIGHT = {"f-p": (0.2, 1), "f-0": (0.0, 1), "f-b3": (0.2, 3)}
# d768 Foresight backbones matched to V's 1,591,848,448 parameters (test_foresight_model.py param check), as
# (layers, routed experts per layer, refiner FFN width, backbone layers the refiner reuses): B keeps V's 8 layers with a
# 3-layer dense refiner (0.99975 x V; persistent KV 11 / 8 of V); A cuts to 5 layers so backbone + refiner KV equals V's
# (0.99640 x V); C keeps 8 layers and runs backbone layers 1, 5, 3
# (0-based; 2, 6, 4 counted from 1, the global layer last) again as the refiner on their own current-traversal KV cache
# (0.99963 x V; persistent KV = V's).
FP_LAYOUTS = {"B": (8, 376, 2816, ()), "A": (5, 604, 3072, ()), "C": (8, 383, 0, (1, 5, 3))}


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
    ap.add_argument("--arm", choices=(*ARM_KV, *FORESIGHT), default="v")
    ap.add_argument("--fp-layout", choices=tuple(FP_LAYOUTS), default=None, help="Foresight backbone (required for f-p / f-0 / f-b3)")
    ap.add_argument("--microbatches", type=int, default=1,
                    help="gradient accumulation over this many microbatches per step (microbatch.py; same global batch)")
    ap.add_argument("--prev-pseudo-fusion", action="store_true",
                    help="Previous raw pseudo residual before current fusion/refiner")
    ap.add_argument("--fusion-position", choices=("pre_refiner", "post_refiner"), default="pre_refiner",
                    help="Attach the unchanged previous-pseudo module before or after the native refiner")
    ap.add_argument("--physical-microbatches", type=int, default=None,
                    help="Preserve original logical loss/QB groups with bounded physical gradient batches")
    ap.add_argument("--gradient-capacity-units",type=int,default=None,
                    help="Cap gradient calls to N eighths of global batch; keep smaller exact tail groups")
    ap.add_argument("--gradient-capacity-denominator",type=int,default=8,
                    help="Number of equal global row fractions for physical execution")
    ap.add_argument("--gc-interval",type=int,default=None,
                    help="Execution-only cyclic-GC interval override; native default otherwise")
    return ap


def main() -> None:
    _skip_core_dumps()
    args = build_parser().parse_args()
    if args.prev_pseudo_fusion and (args.arm not in {'f-p','f-b3'} or args.fp_layout != 'C'):
        raise ValueError('Previous-pseudo experiment requires published F-P or F-B3 layout C')
    if (args.arm in FORESIGHT) != (args.fp_layout is not None):
        raise SystemExit("--fp-layout is required for --arm f-p / f-0 / f-b3 and only for them")
    if args.arm in FORESIGHT and args.layers is not None:
        raise SystemExit("--layers does not apply to the Foresight arms (the layout sets the backbone)")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stdout)

    import jmp
    from fray.cluster import ResourceConfig
    from levanter.checkpoint import CheckpointerConfig
    from levanter.data.text.datasets import LmDataConfig
    from levanter.distributed import DistributedConfig
    from levanter.tracker.json_logger import JsonLoggerConfig
    from levanter.trainer import TrainerConfig

    from experiments.grug.moe_hero_ep import train as grug_train
    from experiments.grug.moe_hero_ep.hero_recipe import HERO_MIXED_PRECISION_BY_MASTER_PARAM_MODE
    from h800_compat import patch_checkpoint_write_copies_source, patch_single_device_newton_schulz, register_h800_for_pallas
    from recipe import GC_INTERVAL, Z_LOSS_WEIGHT, local_input_config, ladder_schedule, model_config, optimizer_config

    model = model_config(shape=args.shape, layers=args.layers, flavor=args.flavor)
    rung_batch, rung_steps = ladder_schedule(model, args.shape)
    if args.arm in FORESIGHT:
        import dataclasses

        fp_layers, fp_experts, fp_refiner_ffn, fp_reuse = FP_LAYOUTS[args.fp_layout]
        # Set after _small_model, which rounds depth up to even; GrugModelConfig itself takes any depth.
        model = dataclasses.replace(model_config(shape=args.shape, flavor=args.flavor, experts=fp_experts), num_layers=fp_layers)
    args.batch = args.batch or rung_batch
    args.schedule_steps = args.schedule_steps or rung_steps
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
        gc_interval=GC_INTERVAL if args.gc_interval is None else args.gc_interval,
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
        import loop_model

        loop_model.install(traversals=2, kv=ARM_KV[args.arm])
    elif args.arm in FORESIGHT:
        import foresight_model
        from levanter.tokenizers import load_tokenizer

        eod_id = load_tokenizer(os.environ["MARIN_TOKENIZER_DIR"]).eos_token_id
        fp_lambda, fp_candidates = FORESIGHT[args.arm]
        foresight_model.install(future_lambda=fp_lambda, eod_id=eod_id, refiner_ffn=fp_refiner_ffn, refiner_reuse=fp_reuse,
                                candidates=fp_candidates, previous_fusion=args.prev_pseudo_fusion,
                                fusion_position=args.fusion_position)
        refiner = f"reuses layers {fp_reuse} (0-based)" if fp_reuse else f"3 x FFN {fp_refiner_ffn}"
        print(f"[train] foresight layout {args.fp_layout}: {model.num_layers} layers x {model.num_experts} experts, refiner "
              f"{refiner}, {fp_candidates} draft candidate(s), future CE weight {fp_lambda}, end-of-document id {eod_id}", flush=True)
    if args.physical_microbatches is not None:
        if not args.prev_pseudo_fusion:
            raise ValueError('Bounded logical execution is scoped to the new fusion experiment')
        from moe_fusion.logical_microbatch import install as install_logical_batches
        capacity=(args.gradient_capacity_denominator,args.gradient_capacity_units) if args.gradient_capacity_units is not None else None
        install_logical_batches(args.physical_microbatches, args.microbatches,capacity_units=capacity)
        print(f'[train] physical gradient groups={args.physical_microbatches}; '
              f'published logical loss/QB groups={args.microbatches}; global batch unchanged',flush=True)
    elif args.microbatches > 1:
        import microbatch

        microbatch.install(args.microbatches)
        print(f"[train] gradient accumulation over {args.microbatches} microbatches of {args.batch // args.microbatches} "
              f"sequences (global batch {args.batch})", flush=True)
    if args.prev_pseudo_fusion:
        from moe_fusion.control import install as install_control
        install_control(args.run_dir)
        from moe_fusion.optim import install as install_previous_output_optimizer
        install_previous_output_optimizer()
        from moe_fusion.health import install as install_health
        install_health()
    print(f"[train] run={args.run_id} arm={args.arm} shape={args.shape} flavor={args.flavor} layers={model.num_layers} batch={args.batch} "
          f"schedule={args.schedule_steps} stop={args.stop_step} save_every={args.save_every} data={args.data} seed={args.seed} "
          f"data_seed={args.data_seed} eval={args.eval_root and f'{args.eval_root} every {args.eval_every}'} "
          f"process={args.process_id}/{args.num_processes} coordinator={args.coordinator}", flush=True)
    print(f"[train] optimizer={optimizer}", flush=True)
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
