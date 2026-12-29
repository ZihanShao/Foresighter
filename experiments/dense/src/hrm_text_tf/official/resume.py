"""Mid-epoch checkpoint resume for the official entrypoint.

Upstream ``V1Dataset``/``MultipackDistributedBatchSampler`` keep no intra-epoch
cursor: ``_load_dataset_before_epoch_begin`` rebuilds the sampler and
``MultipackDistributedBatchSampler.iter`` restarts from a local ``start_index``
of zero. The upstream checkout must stay clean, so the cursor is installed from
here instead: the freshly built sampler is wrapped so its iterator skips the
batches already consumed in the resumed epoch.

Data order is baked offline per epoch and there is no runtime shuffling, so a
batch offset is an exact position rather than an approximation. Runtime
forward/backward is deterministic (no dropout anywhere in the model), and the
Lookahead arm carries no recurrent state, so model + optimizer + step + epoch
cursor is a complete resume set.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

_ORIGINAL_LOAD = {}


class _OffsetBatchSampler:
    """Delegate to the upstream multipack sampler, skipping the first N batches."""

    def __init__(self, inner, offset):
        self._inner = inner
        self._offset = offset

    def iter(self):
        for index, batch in enumerate(self._inner.iter()):
            if index >= self._offset:
                yield batch

    def __getattr__(self, name):
        # Guard against recursion while unpickling, before _inner is bound.
        if name in ("_inner", "_offset"):
            raise AttributeError(name)
        return getattr(self._inner, name)


def _load_dataset_with_cursor(self):
    _ORIGINAL_LOAD[type(self)](self)
    offset = int(getattr(self, "_resume_offset", 0) or 0)
    if offset:
        self._sampler = _OffsetBatchSampler(self._sampler, offset)
        self._resume_offset = 0


def install_epoch_cursor(loader, epoch_index, batch_offset):
    """Resume ``batch_offset`` batches into data epoch ``epoch_index``.

    Must run before the DataLoader iterator is created: the loader keeps a
    persistent worker, so later mutations never reach the worker's copy.
    """
    dataset = loader.dataset
    cls = type(dataset)
    if cls not in _ORIGINAL_LOAD:
        _ORIGINAL_LOAD[cls] = cls._load_dataset_before_epoch_begin
        cls._load_dataset_before_epoch_begin = _load_dataset_with_cursor
    dataset._epoch = int(epoch_index)
    dataset._resume_offset = int(batch_offset)


def read_receipt(checkpoint):
    """Read and validate a step or epoch checkpoint receipt."""
    invalid = Path(checkpoint).parent.parent / "resume_invalid.json"
    if invalid.exists():
        raise ValueError("checkpoint run is invalid for resume: " +
                         json.loads(invalid.read_text())["reason"])
    receipt = json.loads((Path(checkpoint) / "receipt.json").read_text())
    for key in ("epoch", "step", "epoch_step", "input_tokens", "response_labels", "examples"):
        if type(receipt.get(key)) is not int or receipt[key] < 0:
            raise ValueError(f"checkpoint receipt needs a nonnegative integer {key}")
    return receipt


def sampling_replicas(recipe):
    execution = recipe.get("execution", {})
    redistribution = execution.get("redistribution")
    replicas = (redistribution["reference_replicas"] if redistribution else
                execution.get("virtual_replicas", recipe["world_size"]))
    if type(replicas) is not int or replicas < 1:
        raise ValueError("saved sampling replicas must be a positive integer")
    return replicas


def automatic_resume_layout(recipe, *, world, arm="lookahead"):
    """Choose accumulation or whole-document placement without changing bins."""
    if type(world) is not int or world < 1:
        raise ValueError("world size must be a positive integer")
    replicas = sampling_replicas(recipe)
    if replicas % world == 0:
        return {"accumulation_steps": replicas // world, "reference_replicas": None}
    if world % replicas == 0 and arm == "lookahead":
        return {"accumulation_steps": 1, "reference_replicas": replicas}
    raise ValueError(f"cannot preserve {replicas} sampling bins on {world} GPUs: "
                     "use a divisor of the saved bins, or a multiple for Lookahead")


def resume_configuration(checkpoint):
    """Locate a saved flattened config rather than guessing an architecture."""
    parent = Path(checkpoint).expanduser().resolve().parent.parent
    for name in ("config.yaml", "recovered_config.yaml"):
        path = parent / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"saved config missing in {parent}; supply --config explicitly")


def resume_tracking(checkpoint, recipe, *, mode=None, entity=None, metadata=None):
    """Resolve original tracking identity, failing closed for missing IDs."""
    path = Path(checkpoint).expanduser().resolve().parent.parent / "wandb.json"
    saved = json.loads(path.read_text()) if path.is_file() else None
    defaults = recipe.get("tracking", {})
    mode = mode or defaults.get("mode", "online" if saved else "disabled")
    if mode == "disabled":
        return mode, None
    if saved is None or not isinstance(saved.get("id"), str) or not saved["id"].strip():
        raise ValueError("W&B resume requires the source wandb.json with its original run ID; "
                         "use --wandb-mode disabled for an untracked diagnostic")
    # Tracking receipts are public launch metadata; never forward arbitrary
    # keys from a user-supplied JSON file into cards or snapshots.
    identity = {**{key: saved[key] for key in
                   ("id", "tags", "url", "history_step", "history_step_offset") if key in saved},
                "entity": saved.get("entity") or defaults.get("entity") or "LoopTF-4-CSPs",
                "project": saved.get("project") or defaults.get("project") or "causal_hrm_text",
                "group": saved.get("group") or defaults.get("group") or "official_recipe",
                "name": saved.get("name") or path.parent.name}
    if metadata is not None:
        relocated = json.loads(Path(metadata).read_text())
        # An explicit relocation receipt may change the project after a remote
        # move, but cannot substitute a different run or rewrite its history.
        for key in ("id", "entity", "name", "group"):
            if relocated.get(key) != identity[key]:
                raise ValueError(f"W&B relocation must preserve saved {key}")
        project = relocated.get("project")
        if not isinstance(project, str) or not project.strip() or "/" in project:
            raise ValueError("W&B relocation requires a project slug")
        identity.update(project=project, url=relocated.get("url", identity.get("url")))
    if entity is not None and entity != identity["entity"]:
        raise ValueError("W&B resume entity must match the saved run identity")
    if mode == "offline":
        raise ValueError("same-run W&B resume requires online history; use online or disabled")
    return mode, identity


def gradient_normalization(*, world, reference_replicas=None, parent_recipe=None,
                           receipt=None):
    """Keep FSDP SUM gradients in the units of the saved optimizer moments.

    The wrapper divides by global responses / physical ranks, except whole-
    document redistribution already substitutes its reference rank count.
    Accumulation/virtual sampling ranks do not set the gradient units. Legacy
    checkpoints used their physical world size (or redistribution reference).
    Persist the original reference across every subsequent resume, not merely
    the most recent world size. Reporting losses remain token means.
    """
    def positive(value):
        if type(value) is not int or value < 1:
            raise ValueError("gradient normalization requires positive integer replicas")
        return value

    physical = positive(world)
    denominator_replicas = (physical if reference_replicas is None else
                            positive(reference_replicas))
    reference = denominator_replicas
    if parent_recipe is not None:
        execution = parent_recipe.get("execution", {})
        if execution.get("gradient_reduction", "sum") != "sum":
            raise ValueError("resume requires the saved FSDP SUM gradient reduction")
        redistribution = execution.get("redistribution")
        legacy_reference = (redistribution["reference_replicas"] if redistribution else
                            parent_recipe["world_size"])
        reference = positive(execution.get("gradient_reference_replicas", legacy_reference))
    if receipt is not None:
        saved = receipt.get("gradient_reference_replicas", reference)
        if positive(saved) != reference:
            raise ValueError("checkpoint and recipe gradient reference replicas disagree")
        if receipt.get("gradient_reduction", "sum") != "sum":
            raise ValueError("checkpoint gradient reduction disagrees with FSDP SUM")
    return {"gradient_reduction": "sum", "gradient_reference_replicas": reference,
            "gradient_scale": reference / denominator_replicas}


def resume_position(receipt, parent_recipe, *, world, accumulation, reference_replicas=None):
    """Translate the loader cursor while retaining the saved multipack bins.

    For example, DP8/accum4 and DP32/accum1 both consume the same 32
    virtual bins per update, but their per-rank loader offsets differ by four.
    The source receipt remains unchanged; only the new loader cursor changes.
    """
    execution = parent_recipe.get("execution", {})
    previous_accumulation = execution.get("accumulation_steps", 1)
    if receipt.get("accumulation_steps", previous_accumulation) != previous_accumulation:
        raise ValueError("checkpoint and recipe accumulation disagree")
    previous_replicas = sampling_replicas(parent_recipe)
    target_replicas = reference_replicas or world * accumulation
    if previous_replicas != target_replicas:
        raise ValueError("resume must retain the saved multipack replica count")
    if receipt.get("reference_replicas", previous_replicas) != previous_replicas:
        raise ValueError("checkpoint and recipe reference replicas disagree")
    updates = receipt["epoch_step"]
    previous_cursor = receipt.get("epoch_micro_step", updates * previous_accumulation)
    if previous_cursor != updates * previous_accumulation:
        raise ValueError("resume cursor is not at a complete accumulation boundary")
    return {
        "source_world_size": parent_recipe["world_size"],
        "source_accumulation_steps": previous_accumulation,
        "source_epoch_micro_step": previous_cursor,
        "world_size": world,
        "accumulation_steps": accumulation,
        "reference_replicas": target_replicas,
        "epoch_micro_step": updates * accumulation,
        **gradient_normalization(world=world, reference_replicas=reference_replicas,
                                 parent_recipe=parent_recipe, receipt=receipt),
    }


def restore_training_state(model, optimizer, checkpoint):
    """DCP load of the model and AdamATan2/EMA state saved by this entrypoint."""
    state = {"model": model.state_dict(),
             "optim": get_optimizer_state_dict(model, optimizer)}
    dcp.load(state, checkpoint_id=str(checkpoint))
    model.load_state_dict(state["model"])
    set_optimizer_state_dict(model, optimizer, state["optim"])


def tracking_step_offset(starting_step, sdk_step, saved_history_step):
    """Keep W&B history monotonic even if the resumed SDK reports step zero."""
    return max(0, max(sdk_step, saved_history_step + 1) - starting_step)


def saved_tracking_history(receipt, tracking):
    """Protect queued local logs even when the remote summary has not caught up."""
    return max(int(tracking.get("history_step", -1)),
               receipt["step"] + int(tracking.get("history_step_offset", 0)))
