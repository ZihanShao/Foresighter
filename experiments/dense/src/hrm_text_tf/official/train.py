"""AdamATan2/EMA training adapter for HRM and Lookahead.

Reuses the pinned upstream model, loader, FSDP policy, optimizer and LR/BP rules.
Health logging and bounded debug runs never shorten the learning-rate horizon.
No production change is made to the source checkout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

from loop_transformer_backends.gate_diagnostics import GateStatistics

from .attention import install, make_layout
from .config import (REVISION, load_overrides, split_experiment, tracking_tags,
                     validate_experiment_receipt, validate_recipe, resolve_tracking_project)
from .gradient_clipping import clip_global_grad_norm_, validate_max_grad_norm
from .pass_schedule import PassAccounting, verify_rank_contract
from .resume import (install_epoch_cursor, read_receipt, restore_training_state,
                     automatic_resume_layout, gradient_normalization, resume_configuration,
                     resume_position, resume_tracking as resolve_resume_tracking,
                     saved_tracking_history,
                     tracking_step_offset as resume_tracking_offset)
from .virtual_replicas import install as install_virtual_replicas
from .redistribution import ReferenceLayout, install_loader
from .reference_options import resolve_reference_options
from .runtime_cache import configure_runtime_caches
from .training_budget import deadline_reached, validate_stop_time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def local_tensor(value):
    return value.to_local() if hasattr(value, "to_local") else value


def scalar_health(model, optimizer):
    """FP32 local-shard sums and finite checks, reduced once across all ranks."""
    device = torch.device("cuda", torch.cuda.current_device())
    sums = torch.zeros(4, device=device, dtype=torch.float64)
    for parameter in model.parameters():
        weight = local_tensor(parameter.detach()).float()
        sums[0] += weight.double().square().sum()
        sums[3] += (~weight.isfinite()).sum()
        if parameter.grad is not None:
            grad = local_tensor(parameter.grad.detach()).float()
            sums[1] += grad.double().square().sum()
            sums[3] += (~grad.isfinite()).sum()
        state = optimizer.state.get(parameter, {})
        for name in ("exp_avg", "exp_avg_sq", "param_ema"):
            if name in state:
                value = local_tensor(state[name]).float()
                sums[3] += (~value.isfinite()).sum()
                if name == "param_ema":
                    sums[2] += (weight - value).double().square().sum()
    dist.all_reduce(sums)
    values = sums.cpu().tolist()
    return {
        "weight_norm": values[0] ** 0.5,
        "grad_norm": values[1] ** 0.5,
        "ema_distance": values[2] ** 0.5,
        "nonfinite_values": int(values[3]),
    }


def health_for_logging(before, after, clip_metrics):
    """Keep gradient diagnostics pre-clipping; weights/EMA remain post-update."""
    if after is None:
        return None
    report = dict(after)
    report["grad_norm"] = before["grad_norm"]
    if clip_metrics:
        report["grad_norm"] = clip_metrics["train/grad_norm_before_clip"]
        report["grad_norm_after_clip"] = after["grad_norm"]
    return report


def state_digest(model, optimizer):
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        digest.update(name.encode())
        for value in (parameter.detach(), *optimizer.state.get(parameter, {}).values()):
            if isinstance(value, torch.Tensor):
                array = local_tensor(value).detach().cpu().contiguous()
                digest.update(array.reshape(-1).view(torch.uint8).numpy().tobytes())
            else:
                digest.update(str(value).encode())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--config", type=Path,
                        help="Pinned config; defaults to the source run's config on resume")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--arm", choices=("hrm", "lookahead", "hrm_fbw"),
                        help="Optional legacy selector; otherwise read the experiment config")
    parser.add_argument(
        "--max-steps", type=int, default=0, help="Debug exit only; never changes LR/BP horizon"
    )
    parser.add_argument(
        "--force-bp", type=int, default=0, help="Debug only: exercise later BP memory/gradients"
    )
    parser.add_argument(
        "--debug-step-offset",
        type=int,
        default=0,
        help="Debug only: exercise peak LR without altering its horizon",
    )
    parser.add_argument("--benchmark-execution", action="store_true",
                        help="Bounded diagnostic using production logging/health cadence")
    parser.add_argument("--force-passes", type=int, choices=(2, 3), default=None,
                        help="Debug-only HRM-FBW pass count for execution benchmarks")
    parser.add_argument("--checkpointing", action="store_true",
                        help="Opt in to activation recomputation; disabled by default")
    parser.add_argument("--checkpointing-skip-every", type=int, default=0,
                        help="With checkpointing, retain activations for every Nth block")
    parser.add_argument("--checkpointing-retain-two-thirds-k2", action="store_true",
                        help="HRM-FBW: retain two-thirds at K2; use skip-every at other K")
    parser.add_argument("--checkpointing-min-passes", type=int, choices=(2, 3), default=0,
                        help="Lookahead: checkpoint all blocks only on updates with at least this K")
    parser.add_argument("--continuation-checkpoint", type=Path,
                        help="Override the local archive directory in a continuation preset")
    parser.add_argument("--compile-blocks", action="store_true")
    parser.add_argument("--compile-hrm-stacks", action="store_true",
                        help="Lookahead HRM-cycle: compile repeated L/H stacks; model FSDP, no recomputation")
    parser.add_argument("--share-projection-weights", action="store_true",
                        help="Lookahead: pack projection weights once per forward; model FSDP, no recomputation")
    parser.add_argument("--compile-optimizer", action="store_true")
    parser.add_argument("--compile-vocabulary-loss", action="store_true",
                        help="Lookahead: fuse vocabulary loss reductions and dtype casts")
    parser.add_argument("--split-pseudo-attention", action="store_true",
                        help="Lookahead: factor pseudo attention into prefix and own-token terms")
    parser.add_argument("--compile-a2-mix", action="store_true",
                        help="Lookahead: fuse candidate embedding lookup, weighting and reduction")
    parser.add_argument("--batch-pseudo-candidates", action="store_true",
                        help="Lookahead independent candidates: batch all branches into one pseudo forward")
    parser.add_argument("--lookahead-fsdp-grouping", choices=("block", "model"), default="block",
                        help="Lookahead: group FSDP communication per block or for the whole model")
    parser.add_argument("--hrm-fsdp-grouping", choices=("block", "model"), default="block",
                        help="HRM-FBW: group FSDP communication per block or for the whole model")
    parser.add_argument("--stop-at-unix-time", type=float,
                        help="Save and stop after the first update reaching this wall-clock "
                             "deadline; preserves the configured LR/data horizon")
    parser.add_argument("--max-grad-norm", type=float, default=None,
                        help="Global L2 gradient cap; overrides config, 0 disables")
    parser.add_argument("--accumulation-steps", type=int, default=None,
                        help="Micro-batches per optimizer update; the pinned global token batch "
                             "is split across them instead of being reduced")
    parser.add_argument("--reference-replicas", type=int, default=None,
                        help="Preserve this reference multipack/FSDP objective while distributing "
                             "whole documents over an integer multiple of its ranks")
    parser.add_argument("--health-every", type=int, default=100)
    parser.add_argument("--profile-start-step", type=int, default=0,
                        help="Bounded diagnostic: capture rank0 CPU/CUDA starting at this update")
    parser.add_argument("--profile-steps", type=int, default=3,
                        help="Number of updates in the optional rank0 profiler capture")
    parser.add_argument("--timing-details", action="store_true",
                        help="Write opt-in per-rank host phase timings; no added CUDA synchronization")
    parser.add_argument("--log-every", type=int, default=5)
    parser.add_argument("--reference-suite", type=Path,
                        help="Frozen teacher-forced benchmark subset; opt-in, never training data")
    parser.add_argument("--reference-every", type=int,
                        help="Reference validation interval; default 1000, inherited on resume")
    parser.add_argument("--reference-weights", choices=("model", "ema", "both"))
    parser.add_argument("--reference-capacity", type=int,
                        help="Packed tokens per validation forward per rank; no truncation")
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default=None,
                        help="Defaults to the source tracking mode on resume, online for fresh runs")
    parser.add_argument("--wandb-entity", default=None,
                        help="W&B team/account slug, not its URL")
    parser.add_argument("--wandb-resume-metadata", type=Path,
                        help="Explicit project relocation receipt for the same saved W&B run")
    parser.add_argument("--save-debug", action="store_true")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Also write checkpoints/fsdp2_step_<step> every N updates; 0 disables")
    parser.add_argument("--save-first-step", action="store_true",
                        help="Also save the first completed update before the regular interval")
    parser.add_argument("--keep-step-checkpoints", type=int, default=0,
                        help="With --save-every, keep only the K newest step checkpoints; 0 keeps all")
    parser.add_argument("--verify-first-checkpoint", action="store_true",
                        help="Read back the first step checkpoint and compare model/optimizer/EMA "
                             "digests on every rank before continuing training")
    parser.add_argument("--resume-from", type=Path,
                        help="Resume this run from a checkpoints/fsdp2_step_* directory")
    args = parser.parse_args()
    validate_stop_time(args.stop_at_unix_time)
    runtime_cache = configure_runtime_caches(args.run_dir)
    parent_recipe = None
    resume_tracking = None
    if args.wandb_resume_metadata and not args.resume_from:
        parser.error("--wandb-resume-metadata requires --resume-from")
    if args.resume_from:
        args.resume_from = args.resume_from.expanduser().resolve()
        parent_recipe = json.loads((args.resume_from.parent.parent / "recipe.json").read_text())
        args.config = args.config or resume_configuration(args.resume_from)
        args.wandb_mode, resume_tracking = resolve_resume_tracking(
            args.resume_from, parent_recipe, mode=args.wandb_mode, entity=args.wandb_entity,
            metadata=args.wandb_resume_metadata)
    if args.config is None:
        parser.error("--config is required for a fresh run")
    args.wandb_mode = args.wandb_mode or "online"
    args.wandb_entity = (resume_tracking["entity"] if resume_tracking else
                         args.wandb_entity or "LoopTF-4-CSPs")
    # Resolve before any CUDA/FSDP construction, on every rank. Explicit layout
    # flags remain supported and are checked against the source cursor below.
    overrides, experiment = split_experiment(load_overrides(args.config), args.arm)
    # Fresh experiments honor the preset's W&B destination; resumes keep the
    # saved run identity even if the shared preset has since changed projects.
    tracking_project = resolve_tracking_project(overrides.get("project_name"), resume_tracking)
    reference_parent = (parent_recipe or {}).get("reference_validation") or {}
    reference = resolve_reference_options(
        experiment.reference_validation, reference_parent,
        **{key: getattr(args, "reference_" + key)
           for key in ("suite", "every", "weights", "capacity")})
    args.reference_suite = Path(reference.suite).expanduser() if reference.suite else None
    args.reference_every, args.reference_weights = reference.every, reference.weights
    args.reference_capacity = reference.capacity
    if args.reference_suite and not (args.reference_suite / "manifest.json").is_file():
        raise FileNotFoundError(
            f"Reference suite is missing: {args.reference_suite}. "
            "Prepare it with scripts/data_preparation/hrm_text/prepare_hrm_reference.sh")
    args.arm = experiment.arm
    tracking_group = resume_tracking["group"] if resume_tracking else experiment.recipe_profile
    if parent_recipe is not None and args.accumulation_steps is None and args.reference_replicas is None:
        selected = automatic_resume_layout(
            parent_recipe, world=int(os.environ.get("WORLD_SIZE", "1")), arm=args.arm)
        args.accumulation_steps = selected["accumulation_steps"]
        args.reference_replicas = selected["reference_replicas"]
    if args.accumulation_steps is None:
        args.accumulation_steps = 1
    if parent_recipe is not None:
        resume_position(read_receipt(args.resume_from), parent_recipe,
                        world=int(os.environ.get("WORLD_SIZE", "1")),
                        accumulation=args.accumulation_steps,
                        reference_replicas=args.reference_replicas)
    if (args.force_bp or args.debug_step_offset) and not args.max_steps:
        raise ValueError("force-bp/step-offset are diagnostic overrides only")
    if args.benchmark_execution and not args.max_steps:
        raise ValueError("benchmark-execution requires a bounded diagnostic")
    if args.profile_start_step and (not args.max_steps or args.profile_steps < 1):
        raise ValueError("profiling requires bounded max-steps and positive profile-steps")
    if args.checkpointing_skip_every and (
            not args.checkpointing or args.checkpointing_skip_every < 2
            or args.arm not in {"hrm", "hrm_fbw"}):
        raise ValueError("checkpointing-skip-every requires native HRM checkpointing and N >= 2")
    if args.force_passes is not None and (not args.max_steps or args.arm != "hrm_fbw"):
        raise ValueError("force-passes requires a bounded HRM-FBW diagnostic")
    if args.checkpointing_retain_two_thirds_k2 and (
            not args.checkpointing or args.arm != "hrm_fbw"):
        raise ValueError("K2 activation retention requires HRM-FBW checkpointing")
    if args.health_every < 1 or args.log_every < 1 or args.max_steps < 0:
        raise ValueError("invalid diagnostic/log intervals")
    if args.reference_every < 1 or not 2 <= args.reference_capacity <= 4096:
        raise ValueError("invalid reference validation interval/capacity")
    if args.save_every < 0 or args.keep_step_checkpoints < 0:
        raise ValueError("invalid checkpoint interval/retention")
    if args.verify_first_checkpoint and not (args.save_every or args.save_first_step):
        raise ValueError("first checkpoint verification requires a step checkpoint")
    if args.accumulation_steps < 1:
        raise ValueError("accumulation steps must be a positive integer")
    if args.compile_vocabulary_loss and args.arm != "lookahead":
        raise ValueError("compiled vocabulary loss requires the Lookahead arm")
    if (args.compile_hrm_stacks or args.share_projection_weights) and (
            args.arm != "lookahead" or args.lookahead_fsdp_grouping != "model"
            or args.checkpointing or args.checkpointing_min_passes):
        raise ValueError("HRM stack/packing optimizations require Lookahead, model FSDP and recomputation off")
    if (args.split_pseudo_attention or args.compile_a2_mix or args.batch_pseudo_candidates) and args.arm != "lookahead":
        raise ValueError("pseudo execution optimizations require the Lookahead arm")
    if args.lookahead_fsdp_grouping != "block" and args.arm != "lookahead":
        raise ValueError("model FSDP grouping requires the Lookahead arm")
    if args.hrm_fsdp_grouping != "block" and args.arm != "hrm_fbw":
        raise ValueError("HRM model FSDP grouping requires the HRM-FBW arm")
    if args.reference_replicas is not None:
        if args.arm != "lookahead" or args.accumulation_steps != 1 or experiment.continuation:
            raise ValueError("reference redistribution requires Lookahead, accumulation=1, "
                             "and no cross-architecture continuation")
    max_grad_norm = validate_max_grad_norm(
        (parent_recipe.get("max_grad_norm", experiment.max_grad_norm)
         if parent_recipe is not None else experiment.max_grad_norm)
        if args.max_grad_norm is None else args.max_grad_norm)
    continuation = experiment.continuation
    if args.continuation_checkpoint:
        from dataclasses import replace

        if continuation is None:
            raise ValueError("--continuation-checkpoint requires a continuation preset")
        continuation = replace(continuation, checkpoint=str(args.continuation_checkpoint))
    if continuation and args.debug_step_offset:
        raise ValueError("continuation restores its step; debug-step-offset is incompatible")
    if args.resume_from:
        if args.debug_step_offset:
            raise ValueError("--resume-from restores its own step; debug-step-offset is incompatible")
    if args.checkpointing_min_passes:
        if args.checkpointing or args.arm != "lookahead":
            raise ValueError("conditional checkpointing requires Lookahead without --checkpointing")
        if args.checkpointing_min_passes > experiment.lookahead.num_passes:
            raise ValueError("checkpoint threshold exceeds maximum K")
    if args.force_bp and args.arm not in {"hrm", "hrm_fbw"}:
        raise ValueError("force-bp is only applicable to HRM")
    source = args.source.resolve()
    revision = subprocess.check_output(
        ["git", "-C", str(source), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REVISION:
        raise ValueError("upstream revision mismatch")
    subprocess.run(["git", "-C", str(source), "diff", "--exit-code", "HEAD"], check=True)
    sys.path.insert(0, str(source))
    install(source)
    import pretrain as official
    from hydra import compose, initialize_config_dir
    from models.common import wrap_tensor
    from models.transformer import TransformerBlock
    from omegaconf import OmegaConf

    with initialize_config_dir(config_dir=str(source / "config"), version_base=None):
        raw = compose(config_name="cfg_pretrain")
        override = OmegaConf.create(overrides)
        raw = OmegaConf.create(OmegaConf.to_container(raw, resolve=True))
        config_dict = OmegaConf.to_container(OmegaConf.merge(raw, override), resolve=True)
    config_dict["checkpoint_path"] = str(args.run_dir.resolve() / "checkpoints")
    config_dict["run_name"] = args.run_dir.name
    config = official.PretrainConfig(**config_dict)
    validate_recipe(config, experiment.recipe_profile)
    if config.arch.model_dump().get("attn_type") != "causal":
        raise ValueError("causal experiment required")
    if (args.run_dir / "metrics.jsonl").exists() or (args.run_dir / "complete.json").exists():
        raise FileExistsError(
            "refusing fresh training in an existing run; choose a new run directory"
        )

    rank, world, local_rank = [
        int(os.environ.get(name, default))
        for name, default in (("RANK", "0"), ("WORLD_SIZE", "1"), ("LOCAL_RANK", "0"))
    ]
    args.reference_layout = (None if args.reference_replicas is None else
                             ReferenceLayout(args.reference_replicas, world,
                                             config.global_batch_size))
    layout = args.reference_layout
    seed_rank = rank if layout is None else layout.placement(rank)[0]
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", local_rank)
    torch.manual_seed(config.seed + seed_rank)
    random.seed(config.seed + seed_rank)
    np.random.seed(config.seed + seed_rank)
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    accumulation = args.accumulation_steps
    if layout is None and config.global_batch_size % (world * accumulation):
        raise ValueError("global batch must divide world size times accumulation steps")
    # Tokens this rank sees per micro-batch; the update still covers the whole
    # pinned global batch, so accumulation changes memory, not the recipe.
    local_capacity = config.global_batch_size // (world * accumulation)
    micro_batch_tokens = config.global_batch_size if layout else local_capacity * world
    print(
        json.dumps({"rank": rank, "stage": "build", "local_token_capacity": local_capacity,
                    "accumulation_steps": accumulation}),
        flush=True,
    )

    if args.arm == "lookahead":
        from .lookahead import install_builder

        install_builder(official, args, experiment.lookahead, experiment.pass_schedule,
                        losses=experiment.losses)
    if args.arm == "hrm_fbw":
        from .hrm_feedback import install_builder as install_hrm_feedback

        install_hrm_feedback(official, args, experiment.fbw, experiment.pass_schedule)
    if experiment.kv_reuse is not None:
        from .kv_reuse import install_builder as install_kv_reuse

        install_kv_reuse(official)
    native_blocks = []
    if args.checkpointing or args.compile_blocks or args.hrm_fsdp_grouping == "model":
        from itertools import count
        from .block_execution import preserve_block_input_casts, retain_block

        block_indices = count(1)
        original_init = TransformerBlock.__init__

        def initialize_block(self, config):
            original_init(self, config)
            index = next(block_indices)
            self._execution_active_passes = 3
            native_blocks.append(self)
            forward = self.forward
            if args.compile_blocks:
                forward = torch.compile(forward, dynamic=False)
            if args.hrm_fsdp_grouping == "model":
                # Moving FSDP to the root must retain the original per-block
                # mixed-precision casts, including the fp32 RoPE buffers.
                forward = preserve_block_input_casts(forward, torch.bfloat16)
            if args.checkpointing:
                from torch.utils.checkpoint import checkpoint

                def checkpointed(*a, **kw):
                    retained = retain_block(
                        index, self._execution_active_passes,
                        skip_every=args.checkpointing_skip_every,
                        retain_two_thirds_k2=args.checkpointing_retain_two_thirds_k2)
                    if torch.is_grad_enabled() and not retained:
                        return checkpoint(forward, *a, use_reentrant=False, **kw)
                    return forward(*a, **kw)

                self.forward = checkpointed
            else:
                self.forward = forward

        TransformerBlock.__init__ = initialize_block
    # Upstream sizes every loader batch as global_batch_size // world, so
    # accumulation is built by handing init_train the micro-batch global size and
    # restoring the pinned value: the update count and LR horizon must stay the
    # ones the full global batch implies, hence the explicit total_steps below.
    micro_config = (config if accumulation == 1 else
                    config.model_copy(update={"global_batch_size": local_capacity * world}))
    # Keep the sampler packing for the rank count the pinned global batch implies,
    # not for the ranks we happen to have: otherwise accumulation would silently
    # repartition the token stream and update k would cover different documents
    # than the full-rank run. Before init_train so the loader's persistent worker
    # inherits it, and before any resume cursor, which wraps _sampler afterwards.
    virtual_replicas = install_virtual_replicas(accumulation, world)
    if layout is not None:
        install_loader(official, layout)
        virtual_replicas = layout.reference_replicas
    train_state, loader, _metadata = official.init_train(micro_config, rank, world)
    train_state.total_steps = int(config.epochs * _metadata.total_length
                                  // config.global_batch_size)
    model, optimizer = train_state.model, train_state.optim
    reference_validator = None
    if args.reference_suite:
        from .reference_validation import ReferenceValidator

        tokenizer_info = _metadata.tokenizer_info
        if hasattr(tokenizer_info, "model_dump"):
            tokenizer_info = tokenizer_info.model_dump()
        reference_validator = ReferenceValidator(
            args.reference_suite, tokenizer_info, capacity=args.reference_capacity,
            weights=args.reference_weights)
        if (reference_parent and
                args.reference_suite.resolve() == Path(reference_parent["suite"]).resolve() and
                reference_parent["manifest_sha256"] != reference_validator.manifest_sha256):
            raise ValueError("Saved reference suite was modified in place")
        verify_rank_contract(reference_validator.receipt() | {"every": args.reference_every})
    train_state.step = args.debug_step_offset
    source_receipt = continuation_receipt = None
    gradient_policy = gradient_normalization(
        world=world, reference_replicas=None if layout is None else layout.reference_replicas)
    first_epoch = 1
    if continuation is not None and not args.resume_from:
        from .continuation import prepare_continuation

        source_receipt, continuation_receipt = prepare_continuation(
            continuation, config, train_state, loader, world, revision)
        first_epoch = source_receipt["epoch"] + 1
        gradient_policy = gradient_normalization(
            world=world, reference_replicas=None if layout is None else layout.reference_replicas,
            parent_recipe=json.loads((Path(continuation.checkpoint) / "recipe.json").read_text()),
            receipt=source_receipt)
    resume_receipt = resume_execution = None
    if args.resume_from:
        # Same-arm resume inside the original horizon. Changing physical ranks
        # is valid when the saved virtual bins and optimizer-update cursor stay
        # fixed; floating-point reductions can differ across execution layouts.
        resume_receipt = read_receipt(args.resume_from)
        if continuation is not None:
            from .continuation import resumed_continuation

            continuation_receipt = resumed_continuation(
                continuation, parent_recipe, resume_receipt,
                total_steps=train_state.total_steps, seed=config.seed)
            model.pass_schedule = continuation
        if (parent_recipe["resolved_overrides"] != overrides
                or parent_recipe["upstream_revision"] != revision):
            raise ValueError("resume must retain the pinned configuration and upstream revision")
        validate_experiment_receipt(parent_recipe["architecture"], experiment.receipt())
        validate_experiment_receipt(resume_receipt["architecture"], experiment.receipt())
        if parent_recipe.get("max_grad_norm") != max_grad_norm:
            raise ValueError("resume must retain the saved gradient clipping policy")
        resume_execution = resume_position(
            resume_receipt, parent_recipe, world=world, accumulation=accumulation,
            reference_replicas=None if layout is None else layout.reference_replicas)
        gradient_policy = {key: resume_execution[key] for key in gradient_policy}
        restore_training_state(model, optimizer, args.resume_from)
        train_state.step = resume_receipt["step"]
        first_epoch = resume_receipt["epoch"]
        install_epoch_cursor(loader, resume_receipt["epoch"] - 1,
                             resume_execution["epoch_micro_step"])
        source_receipt = resume_receipt
    starting_step = train_state.step
    schedule_receipt = None
    if args.arm in {"lookahead", "hrm_fbw"}:
        model.pin_training_horizon(train_state.total_steps)
        schedule_receipt = model.schedule_receipt()
        verify_rank_contract({"architecture": experiment.receipt(),
                              "hrm_fsdp_grouping": args.hrm_fsdp_grouping,
                              "checkpointing": {"all": args.checkpointing,
                                                "skip_every": args.checkpointing_skip_every,
                                                "retain_two_thirds_k2": args.checkpointing_retain_two_thirds_k2,
                                                "min_passes": args.checkpointing_min_passes},
                              "accumulation_steps": accumulation,
                              **gradient_policy,
                              "virtual_replicas": virtual_replicas or world,
                              "redistribution": None if layout is None else layout.receipt(),
                              "micro_batch_tokens": micro_batch_tokens,
                              "schedule": schedule_receipt,
                              "max_grad_norm": max_grad_norm,
                              "starting_completed_updates": train_state.step})
    expected = experiment.parameter_count
    actual = sum(p.numel() for p in model.parameters())
    if actual != expected:
        raise ValueError(f"parameter mismatch: {actual} != {expected}")
    if args.compile_optimizer:
        optimizer.step = torch.compile(optimizer.step, fullgraph=False)
    print(
        json.dumps(
            {
                "rank": rank,
                "stage": "built",
                "parameters": actual,
                "estimated_steps": train_state.total_steps,
            }
        ),
        flush=True,
    )

    import wandb
    from wandb.sdk.lib import runid as wandb_runid

    purpose = "debug" if args.max_steps else "product"
    gpu_name = torch.cuda.get_device_name(local_rank)
    tags = tracking_tags(purpose, args.arm, gpu_name, os.environ.get("WANDB_TAGS", ""),
                         recipe_profile=experiment.recipe_profile)
    if experiment.pass_schedule is not None or continuation is not None:
        tags.append("progressive_passes")
    if continuation is not None:
        tags.extend(tag for tag in ("resume", "hrm_to_fbw") if tag not in tags)
    if resume_receipt is not None and "resume" not in tags:
        tags.append("resume")
    if resume_tracking is not None:
        tags.extend(tag for tag in resume_tracking.get("tags", [])
                    if tag not in tags and tag not in {"debug", "product"})
    os.environ["WANDB_TAGS"] = ",".join(tags)
    wb = None
    tracking_receipt = None
    tracking_step_offset = 0
    if rank == 0:
        receipt = {
            "launching_card": os.environ.get("HRM_LAUNCHING_CARD"),
            "upstream_revision": revision,
            "recipe": config.model_dump(),
            "parameters": actual,
            "world_size": world,
            "local_batch_tokens": local_capacity if layout is None else None,
            "estimated_total_steps": train_state.total_steps,
            "execution": {
                "stop_at_unix_time": args.stop_at_unix_time,
                "runtime_cache_rank0": runtime_cache,
                "attention": "flex_triton_segmented_causal",
                "checkpointing": args.checkpointing,
                "checkpointing_skip_every": args.checkpointing_skip_every,
                "checkpointing_retain_two_thirds_k2": args.checkpointing_retain_two_thirds_k2,
                "checkpointing_min_passes": args.checkpointing_min_passes,
                "compile_blocks": args.compile_blocks,
                "compile_hrm_stacks": args.compile_hrm_stacks,
                "share_projection_weights": args.share_projection_weights,
                "hrm_fsdp_grouping": args.hrm_fsdp_grouping,
                "compile_optimizer": args.compile_optimizer,
                "compile_vocabulary_loss": args.compile_vocabulary_loss,
                "split_pseudo_attention": args.split_pseudo_attention,
                "compile_a2_mix": args.compile_a2_mix,
                "batch_pseudo_candidates": args.batch_pseudo_candidates,
                "lookahead_fsdp_grouping": args.lookahead_fsdp_grouping,
                "accumulation_steps": accumulation,
                **gradient_policy,
                "virtual_replicas": virtual_replicas or world,
                "micro_batch_tokens": micro_batch_tokens,
                "redistribution": None if layout is None else layout.receipt(),
            },
            "debug": {
                "max_steps": args.max_steps,
                "force_bp": args.force_bp,
                "force_passes": args.force_passes,
                "benchmark_execution": args.benchmark_execution,
                "step_offset": args.debug_step_offset,
            },
            "data_order": (
                "official multipack, no holdout, upstream per-epoch drop_last"
                + (f", packed for {virtual_replicas} virtual replicas"
                   if virtual_replicas else "")),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": gpu_name,
            "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
            "resolved_overrides": overrides,
            "continuation": continuation_receipt,
            "resume": resume_receipt,
            "resume_execution": resume_execution,
            "checkpointing_interval": {"save_every": args.save_every,
                                       "keep_step_checkpoints": args.keep_step_checkpoints,
                                       "save_first_step": args.save_first_step,
                                       "verify_first": args.verify_first_checkpoint},
            "max_grad_norm": max_grad_norm,
            "pass_schedule": schedule_receipt,
            "reference_validation": (None if reference_validator is None else
                                     reference_validator.receipt() | {"every": args.reference_every,
                                         "first_update": True, "training_horizon_changed": False}),
            "tracking": {"mode": args.wandb_mode, "entity": args.wandb_entity,
                         "project": tracking_project, "group": tracking_group},
        }
        receipt["architecture"] = experiment.receipt()
        receipt["architecture"]["lookahead"] = None
        if args.arm == "lookahead":
            from dataclasses import asdict

            receipt["architecture"]["lookahead"] = asdict(model.core.lookahead_config)
        receipt["objective"] = (
            "final_H_response_CE" if args.arm == "hrm" else "normalized_feedback_pass_response_CE"
        )
        if experiment.lookahead and experiment.lookahead.refiner_variant == "R2":
            receipt["objective"] = "final_expanded_context_visible_CE_plus_F_times_all_latent_CE_sum"
        if experiment.losses and (experiment.losses.draft_loss_weight
                                  or experiment.losses.future_loss_weight):
            receipt["objective"] += "_with_final_pass_draft_and_future_CE"
        atomic_json(run_dir / "recipe.json", receipt)
        if args.config.resolve() != (run_dir / "config.yaml").resolve():
            import yaml

            (run_dir / "config.yaml").write_text(yaml.safe_dump(load_overrides(args.config)))
        if args.wandb_mode != "disabled":
            saved_history_step = -1
            if resume_tracking and args.wandb_mode == "online":
                # Some SDK versions leave Run.step at zero after resume. Read
                # the server's history cursor before publishing replayed updates.
                tracked = wandb.Api().run(
                    f"{args.wandb_entity}/{tracking_project}/{resume_tracking['id']}")
                saved_history_step = max(
                    saved_tracking_history(resume_receipt, resume_tracking),
                    int(dict(tracked.summary).get("_step") or -1))
                tags.extend(tag for tag in tracked.tags
                            if tag not in tags and tag not in {"debug", "product"})
                os.environ["WANDB_TAGS"] = ",".join(tags)
            wb = wandb.init(
                entity=args.wandb_entity,
                project=tracking_project,
                name=(resume_tracking.get("name", args.resume_from.parent.parent.name)
                      if resume_tracking else args.run_dir.name),
                group=tracking_group,
                tags=tags,
                config=receipt,
                dir=str(run_dir),
                mode=args.wandb_mode,
                **({"id": wandb_runid.generate_id(), "resume": "never"}
                   if continuation and not args.resume_from else {}),
                **({"id": resume_tracking["id"], "resume": "must"} if resume_tracking else {}),
            )
            if resume_tracking:
                if (wb.id != resume_tracking["id"] or wb.entity != args.wandb_entity
                        or wb.project != tracking_project):
                    raise ValueError("effective W&B identity differs from the saved run")
                if (set(wb.tags) & {"debug", "product"} != {purpose}
                        or "resume" not in wb.tags or not set(tags).issubset(wb.tags)):
                    raise ValueError("effective W&B resume tags disagree with launch purpose")
                # Retain existing history when the last logged update is newer
                # than the checkpoint. W&B's internal step must stay monotonic;
                # plots use the actual optimizer step carried in the payload.
                tracking_step_offset = resume_tracking_offset(
                    starting_step, wb.step, saved_history_step)
                wb.define_metric("step")
                wb.define_metric("*", step_metric="step")
            tracking_receipt = {
                "id": wb.id,
                "name": wb.name,
                "url": wb.url,
                "tags": list(wb.tags),
                "project": wb.project,
                "entity": wb.entity,
                "group": tracking_group,
                "history_step_offset": tracking_step_offset,
                "history_step": saved_history_step,
            }
            atomic_json(run_dir / "wandb.json", tracking_receipt)
    dist.barrier()
    cumulative_input = cumulative_labels = cumulative_examples = 0
    if source_receipt:
        cumulative_input = source_receipt["input_tokens"]
        cumulative_labels = source_receipt["response_labels"]
        cumulative_examples = source_receipt["examples"]
    started = time.monotonic()
    last = time.monotonic()
    debug_exit = False
    budget_exit = False
    pass_accounting = PassAccounting()
    if source_receipt:
        pass_accounting.counts["1"] = {"updates": starting_step, "input_tokens": cumulative_input,
                                       "response_labels": cumulative_labels, "examples": cumulative_examples}
    previous_stage = None
    checkpoint_verified = False
    runtime_profile = None

    try:
        for epoch in range(first_epoch, config.epochs + 1):
            model.train()
            resumed_epoch = resume_receipt and epoch == resume_receipt["epoch"]
            epoch_step = resume_receipt["epoch_step"] if resumed_epoch else 0
            # install_epoch_cursor skips loader batches, so its offset counts
            # micro-batches, not optimizer updates.
            epoch_micro_step = (resume_execution["epoch_micro_step"]
                                if resumed_epoch else 0)
            batches = iter(loader)
            while True:
                next_step = train_state.step + 1
                if rank == 0 and args.profile_start_step and next_step == args.profile_start_step:
                    runtime_profile = torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU,
                                    torch.profiler.ProfilerActivity.CUDA],
                        record_shapes=False)
                    runtime_profile.start()
                phase = (torch.profiler.record_function if runtime_profile is not None
                         else lambda name: nullcontext())
                step_started = time.perf_counter()
                micro_batches = []
                try:
                    with phase("hrm/data_next"):
                        micro_batches.append(next(batches))
                except StopIteration:
                    break
                for _ in range(accumulation - 1):
                    try:
                        micro_batches.append(next(batches))
                    except StopIteration:
                        break
                train_state.step += 1
                epoch_step += 1
                step = train_state.step
                loaded_at = time.perf_counter()
                lr = official.update_lr(config, train_state)
                extra = model.compute_train_extra_args(train_state)
                if args.force_passes is not None:
                    extra["active_passes"] = args.force_passes
                    extra["forward_blocks"] = 126 * args.force_passes
                    extra.update(model.bp_receipt(args.force_passes, extra["bp_steps"]))
                for block in native_blocks:
                    block._execution_active_passes = extra.get("active_passes", 1)
                stage_changed = (args.arm in {"lookahead", "hrm_fbw"}
                                 and extra["pass_stage"] != previous_stage)
                if stage_changed:
                    previous_stage = extra["pass_stage"]
                    if rank == 0:
                        with (run_dir / "pass-stages.jsonl").open("a") as handle:
                            handle.write(json.dumps({"step": step, **extra}) + "\n")
                log_step = (step % args.log_every == 0 or step == 1
                            or (bool(args.max_steps) and not args.benchmark_execution) or stage_changed)
                reference_due = reference_validator is not None and (
                    step == starting_step + 1 or step % args.reference_every == 0)
                log_step = log_step or reference_due
                gate_stats = GateStatistics(log_step)
                totals = None
                with phase("hrm/prepare"):
                    prepared = [{key: value.to(device, non_blocking=True)
                                 for key, value in batch.items()}
                                for batch, _info in micro_batches]
                # Upstream divides by the mean per-rank response count of one
                # batch, so each micro-batch loss is a mean over its own tokens
                # and summing them would give accumulation times the update over
                # the full global batch. Rescale every micro-batch by its share
                # of the update's response tokens: the sum is then one update
                # over the whole pinned global batch, and micro-batches holding
                # more response tokens carry proportionally more weight.
                micro_counts = torch.stack([(item["labels"] != -100).sum().double()
                                            for item in prepared])
                dist.all_reduce(micro_counts)
                group_counts = micro_counts.sum()
                scales = (micro_counts / group_counts).float()
                seq_tokens = seq_count = 0
                prepared_at = time.perf_counter()
                with gate_stats.capture():
                    for index, batch in enumerate(prepared):
                        batch_info = micro_batches[index][1]
                        if args.force_bp:
                            extra["bp_steps"] = args.force_bp
                            if args.arm == "hrm_fbw":
                                extra.update(model.bp_receipt(extra["active_passes"],
                                                              args.force_bp))
                        block_mask, documents = make_layout(
                            batch["cu_seqlens"],
                            batch_info["numseqs"],
                            batch_info["total_seqlen"],
                            batch["inputs"].numel(),
                            device=device,
                        )
                        full_batch = (
                            batch
                            | {"block_mask": block_mask}
                            | {
                                key: wrap_tensor(torch.tensor(value, device="cpu"))
                                for key, value in batch_info.items()
                            }
                        )
                        if args.arm in {"lookahead", "hrm_fbw"}:
                            full_batch["documents"] = documents
                        with phase("hrm/forward"):
                            train_state.carry, loss, metrics = model(
                                batch=full_batch, carry=train_state.carry, **extra,
                                **({"global_response_tokens": micro_counts[index]}
                                   if args.arm == "lookahead" else {}),
                            )
                        if not torch.isfinite(loss.detach()).item():
                            raise FloatingPointError(f"nonfinite loss on rank {rank}, step {step}")
                        # Re-normalize from this micro-batch's own mean count to
                        # the mean count of the whole update, then accumulate.
                        # FSDP sums gradients. Preserve the source optimizer's
                        # gradient units even when physical GPU counts change.
                        with phase("hrm/backward"):
                            (loss * scales[index] * gradient_policy["gradient_scale"]).backward()
                        totals = (metrics if totals is None else
                                  {key: (value[0] + totals[key][0], value[1] + totals[key][1])
                                   for key, value in metrics.items()})
                        seq_tokens += batch_info["total_seqlen"]
                        seq_count += batch_info["numseqs"]
                        epoch_micro_step += 1
                        del loss, metrics, full_batch, block_mask, documents
                metrics = totals
                local_counts = torch.tensor([
                    seq_tokens, seq_count,
                    int(deadline_reached(args.stop_at_unix_time, time.time())),
                ], device=device, dtype=torch.int64)
                dist.all_reduce(local_counts)
                inputs, examples, stop_votes = local_counts.tolist()
                budget_exit = stop_votes > 0
                if budget_exit:
                    log_step = True
                    reference_due = reference_validator is not None
                labels = int(group_counts.item())
                cumulative_input += inputs
                cumulative_labels += labels
                cumulative_examples += examples
                backward_at = time.perf_counter()
                inspect_health = (budget_exit or step == 1 or step % args.health_every == 0
                                  or (bool(args.max_steps) and not args.benchmark_execution) or stage_changed)
                with phase("hrm/health_before"):
                    before = scalar_health(model, optimizer) if inspect_health else None
                if before and before["nonfinite_values"]:
                    raise FloatingPointError(f"nonfinite gradient/weight/state: {before}")
                clip_metrics = clip_global_grad_norm_(model.parameters(), max_grad_norm)
                with phase("hrm/optimizer"):
                    optimizer.step()
                with phase("hrm/health_after"):
                    after = scalar_health(model, optimizer) if inspect_health else None
                if after and after["nonfinite_values"]:
                    raise FloatingPointError(f"nonfinite post-update state: {after}")
                health = health_for_logging(before, after, clip_metrics)
                optimizer.zero_grad()
                optimized_at = time.perf_counter()
                reference_metrics = {}
                if reference_due:
                    reference_metrics = reference_validator.run(
                        model, optimizer, extra=extra, arm=args.arm, device=device)
                    if rank == 0:
                        with (run_dir / "reference-validation.jsonl").open("a") as handle:
                            handle.write(json.dumps({"step": step, "epoch": epoch,
                                "manifest_sha256": reference_validator.manifest_sha256,
                                "forward_args": extra, **reference_metrics}) + "\n")
                if args.arm in {"lookahead", "hrm_fbw"}:
                    pass_accounting.add(extra["active_passes"], inputs=inputs,
                                        labels=labels, examples=examples)
                if log_step:
                    with phase("hrm/gate_statistics"):
                        gate_report = gate_stats.finish()
                    reported = official.reduce_metrics(metrics, prefix="train/")
                    if rank == 0:
                        now = time.monotonic()
                        payload = {
                            "step": step,
                            "epoch": epoch,
                            "lr": lr,
                            **gradient_policy,
                            **extra,
                            **reported,
                            **reference_metrics,
                            **gate_report,
                            **clip_metrics,
                            "input_tokens": cumulative_input,
                            "response_labels": cumulative_labels,
                            "examples": cumulative_examples,
                            "seconds_since_log": now - last,
                            "elapsed_seconds": now - started,
                            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
                            "health": health,
                            "pass_accounting": pass_accounting.receipt(),
                        }
                        print(json.dumps(payload), flush=True)
                        with (run_dir / "metrics.jsonl").open("a") as handle:
                            handle.write(json.dumps(payload) + "\n")
                        atomic_json(run_dir / "status.json", {"status": "running", **payload})
                        if wb:
                            logged = {
                                k: v for k, v in payload.items() if isinstance(v, (int, float))
                            }
                            if health:
                                logged.update({f"health/{k}": v for k, v in health.items()})
                            for count, values in pass_accounting.receipt().items():
                                logged.update({f"passes/K{count}/{k}": v for k, v in values.items()})
                            wandb.log(logged, step=step + tracking_step_offset)
                            tracking_receipt["history_step"] = step + tracking_step_offset
                            atomic_json(run_dir / "wandb.json", tracking_receipt)
                        last = now
                if args.timing_details:
                    now = time.perf_counter()
                    with (run_dir / f"timing-rank{rank}.jsonl").open("a") as handle:
                        handle.write(json.dumps({
                            "step": step, "unix_time": time.time(), "rank": rank,
                            "data_s": loaded_at - step_started,
                            "prepare_s": prepared_at - loaded_at,
                            "forward_backward_s": backward_at - prepared_at,
                            "optimizer_health_s": optimized_at - backward_at,
                            "reference_logging_s": now - optimized_at,
                            "host_step_s": now - step_started,
                            "health": inspect_health, "logging": log_step,
                            "input_tokens": seq_tokens,
                            "pack_tokens": [batch["inputs"].numel() for batch, _ in micro_batches],
                            "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
                        }) + "\n")
                if runtime_profile is not None:
                    runtime_profile.step()
                    if step == args.profile_start_step + args.profile_steps - 1:
                        runtime_profile.stop()
                        profile_dir = run_dir / "profile"
                        profile_dir.mkdir(exist_ok=True)
                        runtime_profile.export_chrome_trace(str(profile_dir / "trace.json"))
                        atomic_json(profile_dir / "operators.json", [
                            {"name": item.key, "calls": item.count,
                             "cpu_us": item.cpu_time_total,
                             "self_cpu_us": item.self_cpu_time_total,
                             "device_us": item.device_time_total,
                             "self_device_us": item.self_device_time_total}
                            for item in runtime_profile.key_averages()])
                        atomic_json(profile_dir / "cuda-kernels.json", [
                            {"name": item.name, "duration_us": item.time_range.elapsed_us()}
                            for item in runtime_profile.events()
                            if str(item.device_type).endswith("CUDA")])
                        runtime_profile = None
                save_step = (budget_exit or (args.save_every and step % args.save_every == 0)
                             or (args.save_first_step and step == starting_step + 1))
                if save_step:
                    step_ckpt = run_dir / "checkpoints" / f"fsdp2_step_{step}"
                    dcp.save({"model": model.state_dict(),
                              "optim": get_optimizer_state_dict(model, optimizer)},
                             checkpoint_id=str(step_ckpt))
                    dist.barrier()
                    if args.verify_first_checkpoint and not checkpoint_verified:
                        before_digest = state_digest(model, optimizer)
                        restore_training_state(model, optimizer, step_ckpt)
                        identical = before_digest == state_digest(model, optimizer)
                        agreement = torch.tensor(int(identical), device=device)
                        dist.all_reduce(agreement, op=dist.ReduceOp.MIN)
                        if not agreement.item():
                            raise ValueError("first checkpoint model/optimizer/EMA readback differs")
                        atomic_json(step_ckpt / f"verified-rank{rank}.json",
                                    {"identical": True, "sha256": before_digest})
                        dist.barrier()
                        if rank == 0:
                            verified = {"identical": True, "ranks": world, "step": step,
                                        "model_optimizer_ema": True, "time": time.time(),
                                        "checkpoint": str(step_ckpt)}
                            atomic_json(step_ckpt / "verification.json", verified)
                            atomic_json(run_dir / "first-checkpoint-verified.json", verified)
                        checkpoint_verified = True
                    if rank == 0:
                        atomic_json(step_ckpt / "receipt.json", {
                            "epoch": epoch,
                            "epoch_step": epoch_step,
                            "epoch_micro_step": epoch_micro_step,
                            "accumulation_steps": accumulation,
                            "reference_replicas": virtual_replicas or world,
                            **gradient_policy,
                            "step": train_state.step,
                            "input_tokens": cumulative_input,
                            "response_labels": cumulative_labels,
                            "examples": cumulative_examples,
                            "partial_epoch": True,
                            "stop_reason": "wall_clock_budget" if budget_exit else None,
                            "max_grad_norm": max_grad_norm,
                            "architecture": experiment.receipt(),
                            "pass_schedule": schedule_receipt,
                            "pass_accounting": pass_accounting.receipt(),
                        })
                        if args.keep_step_checkpoints:
                            written = sorted(
                                (run_dir / "checkpoints").glob("fsdp2_step_*"),
                                key=lambda path: int(path.name.rsplit("_", 1)[-1]))
                            for stale in written[:-args.keep_step_checkpoints]:
                                shutil.rmtree(stale, ignore_errors=True)
                    dist.barrier()
                if budget_exit:
                    break
                if args.max_steps and step >= args.max_steps + starting_step:
                    debug_exit = True
                    break
            if epoch_step == 0:
                raise RuntimeError(f"epoch {epoch} produced no optimizer updates; check sampler capacity")
            if not budget_exit and (not debug_exit or args.save_debug):
                checkpoint_id = run_dir / "checkpoints" / f"fsdp2_epoch_{epoch}"
                dcp.save(
                    {
                        "model": model.state_dict(),
                        "optim": get_optimizer_state_dict(model, optimizer),
                    },
                    checkpoint_id=str(checkpoint_id),
                )
                if debug_exit and args.save_debug:
                    before_digest = state_digest(model, optimizer)
                    state = {
                        "model": model.state_dict(),
                        "optim": get_optimizer_state_dict(model, optimizer),
                    }
                    dcp.load(state, checkpoint_id=str(checkpoint_id))
                    model.load_state_dict(state["model"])
                    set_optimizer_state_dict(model, optimizer, state["optim"])
                    if before_digest != state_digest(model, optimizer):
                        raise ValueError("debug checkpoint model/optimizer/EMA roundtrip differs")
                    atomic_json(
                        run_dir / f"checkpoint-roundtrip-rank{rank}.json",
                        {"identical": True, "sha256": before_digest},
                    )
                if rank == 0:
                    atomic_json(
                        checkpoint_id / "receipt.json",
                        {
                            "epoch": epoch,
                            "epoch_step": epoch_step,
                            "epoch_micro_step": epoch_micro_step,
                            "accumulation_steps": accumulation,
                            "reference_replicas": virtual_replicas or world,
                            **gradient_policy,
                            "step": train_state.step,
                            "input_tokens": cumulative_input,
                            "response_labels": cumulative_labels,
                            "examples": cumulative_examples,
                            "debug_partial_epoch": debug_exit,
                            "max_grad_norm": max_grad_norm,
                            "continuation": continuation_receipt,
                            "architecture": experiment.receipt(),
                            "pass_schedule": schedule_receipt,
                            "pass_accounting": pass_accounting.receipt(),
                        },
                    )
            if debug_exit or budget_exit:
                break
        dist.barrier()
        if args.timing_details:
            peaks = [None] * world
            dist.all_gather_object(peaks, {
                "rank": rank, "peak_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30})
            if rank == 0:
                atomic_json(run_dir / "all-rank-memory.json", peaks)
        if rank == 0:
            atomic_json(
                run_dir / "complete.json",
                {
                    "status": ("budget_complete" if budget_exit else
                               "debug_complete" if debug_exit else "complete"),
                    "partial_epoch": budget_exit or debug_exit,
                    "stop_at_unix_time": args.stop_at_unix_time,
                    "final_checkpoint": str(step_ckpt if budget_exit else checkpoint_id)
                        if budget_exit or not debug_exit or args.save_debug else None,
                    "epochs": epoch,
                    "step": train_state.step,
                    "input_tokens": cumulative_input,
                    "response_labels": cumulative_labels,
                    "examples": cumulative_examples,
                    "elapsed_seconds": time.monotonic() - started,
                    "pass_schedule": schedule_receipt,
                    "pass_accounting": pass_accounting.receipt(),
                },
            )
    except BaseException as error:
        atomic_json(
            run_dir / f"failure-rank{rank}.json",
            {"type": type(error).__name__, "error": str(error), "step": train_state.step},
        )
        raise
    finally:
        if runtime_profile is not None:
            runtime_profile.stop()
        if wb:
            wb.finish()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
