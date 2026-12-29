"""Epoch-boundary migration of native HRM model/AdamATan2/EMA into HRM+FBW."""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    get_optimizer_state_dict,
    set_optimizer_state_dict,
)

from .pass_schedule import PassSchedule, PassStage, PinnedPassSchedule


@dataclass(frozen=True)
class Continuation:
    checkpoint: str
    curriculum: tuple

    @classmethod
    def from_dict(cls, raw):
        expected = {"mode", "checkpoint", "preserve_optimizer", "preserve_ema", "curriculum"}
        if not isinstance(raw, dict) or set(raw) != expected:
            raise ValueError("continuation requires mode, checkpoint, preserve_optimizer, preserve_ema, curriculum")
        if raw["mode"] != "hrm_to_fbw" or raw["preserve_optimizer"] is not True or raw["preserve_ema"] is not True:
            raise ValueError("only HRM-to-FBW with optimizer and EMA preservation is supported")
        if not isinstance(raw["checkpoint"], str) or not raw["checkpoint"].strip():
            raise ValueError("continuation checkpoint must be a local archive directory")
        stages = raw["curriculum"]
        if not isinstance(stages, list) or not stages:
            raise ValueError("continuation curriculum must be nonempty")
        parsed = []
        for stage in stages:
            if not isinstance(stage, dict) or set(stage) != {"start_update", "mixture"}:
                raise ValueError("curriculum requires start_update and mixture")
            update = stage["start_update"]
            if type(update) is not int or update < 1 or (parsed and update <= parsed[-1][0]):
                raise ValueError("start_update must be a positive, increasing integer")
            validated = PassSchedule.from_dict({"stages": [{"start_fraction": 0, "mixture": stage["mixture"]}]}, max_passes=3)
            if any(k < 2 for k, _ in validated.stages[0].mixture):
                raise ValueError("continuation supports only K2/K3")
            parsed.append((update, validated.stages[0].mixture))
        return cls(raw["checkpoint"], tuple(parsed))

    def pin(self, total_steps, seed):
        if any(update > total_steps for update, _ in self.curriculum):
            raise ValueError("continuation curriculum exceeds original horizon")
        # Reuse the same rank-independent counter draw; pin integer boundaries exactly.
        schedule = PassSchedule(tuple(PassStage(0 if i == 0 else (u - 1) / total_steps, mix)
                                      for i, (u, mix) in enumerate(self.curriculum)))
        pinned = PinnedContinuationSchedule(schedule, total_steps, seed)
        object.__setattr__(pinned, "starts", tuple(u - 1 for u, _ in self.curriculum))
        return pinned

    def to_dict(self):
        return {"mode": "hrm_to_fbw", "checkpoint": self.checkpoint, "preserve_optimizer": True,
                    "preserve_ema": True, "curriculum": [{"start_update": u, "mixture": dict(m)}
                                                    for u, m in self.curriculum]}


class PinnedContinuationSchedule(PinnedPassSchedule):
    def select(self, completed_updates):
        if completed_updates < self.starts[0]:
            raise ValueError("continuation cannot select passes before its source step")
        return super().select(completed_updates)

    def receipt(self):
        receipt = super().receipt()
        receipt["progress"] = "absolute_optimizer_updates"
        receipt["stages"] = [{"start_update": start + 1, "mixture": dict(stage.mixture)}
                             for start, stage in zip(self.starts, self.schedule.stages, strict=True)]
        return receipt


def read_source(spec, config, *, world_size, revision):
    root = Path(spec.checkpoint).expanduser().resolve()
    recipe = json.loads((root / "recipe.json").read_text())
    inventory = json.loads((root / "checkpoint_inventory.json").read_text())
    epoch = inventory["epoch"]
    if type(epoch) is not int or not 1 <= epoch < config.epochs:
        raise ValueError("source must be a complete epoch before the final epoch")
    checkpoint = root / "checkpoints" / f"fsdp2_epoch_{epoch}"
    receipt = json.loads((checkpoint / "receipt.json").read_text())
    if (recipe["upstream_revision"] != revision or recipe["architecture"]["arm"] != "hrm"
            or recipe["world_size"] != world_size or inventory["source_world_size"] != world_size
            or receipt["epoch"] != epoch or receipt.get("debug_partial_epoch") is not False
            or receipt["step"] != inventory["step"]):
        raise ValueError("source revision/arm/world size/epoch/step mismatch or incomplete epoch")
    current = config.model_dump()
    for key in ("arch", "global_batch_size", "epochs", "lr", "lr_min_ratio", "lr_warmup_steps",
                "weight_decay", "beta1", "beta2", "ema", "seed", "fwd_bwd_dtype"):
        if current[key] != recipe["recipe"][key]:
            raise ValueError(f"continuation recipe mismatch: {key}")
    if current["data"] != recipe["recipe"]["data"]:
        raise ValueError("continuation requires the original dataset configuration")
    if spec.curriculum[0][0] != receipt["step"] + 1:
        raise ValueError("first curriculum update must immediately follow the checkpoint")
    if any(type(receipt.get(key)) is not int or receipt[key] < 0
           for key in ("step", "input_tokens", "response_labels", "examples")):
        raise ValueError("source receipt must contain nonnegative integer training counters")
    if not 0 < receipt["step"] < recipe["estimated_total_steps"]:
        raise ValueError("source step must be inside original horizon")
    spec.pin(recipe["estimated_total_steps"], config.seed)
    return checkpoint, recipe, receipt


def restore_state(model, optimizer, checkpoint):
    """Load source-shaped DTensor destinations without gathering full weights on CPU.

    Only base.* destinations enter DCP. Keep validated target param groups and all
    freshly initialized feedback.* and feedback_source_proj.* optimizer state,
    including EMA and step zero.
    """
    model_state = model.state_dict()
    optim_state = get_optimizer_state_dict(model, optimizer)
    base_model = {k.removeprefix("base."): v for k, v in model_state.items() if k.startswith("base.")}
    base_optim = {k.removeprefix("base."): v for k, v in optim_state["state"].items() if k.startswith("base.")}
    if not base_model or not base_optim or any(
            not k.startswith(("base.", "feedback.")) and k != "feedback_source_proj.weight"
            for k in model_state):
        raise ValueError("expected HRMFeedbackLM with initialized AdamATan2 state")
    reader = dcp.FileSystemReader(checkpoint)
    metadata = reader.read_metadata().state_dict_metadata
    expected = {f"model.{k}": v for k, v in base_model.items()}
    expected.update({f"optim.state.{k}.{slot}": value for k, state in base_optim.items()
                     for slot, value in state.items()})
    source_keys = {k for k in metadata if k.startswith(("model.", "optim.state."))}
    if set(expected) != source_keys:
        raise ValueError("checkpoint model/optimizer keys do not exactly match the native HRM")
    for key, value in expected.items():
        descriptor = metadata[key]
        if (not isinstance(value, torch.Tensor) or tuple(value.shape) != tuple(descriptor.size)
                or value.dtype != descriptor.properties.dtype):
            raise ValueError(f"checkpoint shape/dtype mismatch: {key}")
    for name, state in base_optim.items():
        if set(state) != {"step", "exp_avg", "exp_avg_sq", "param_ema"}:
            raise ValueError(f"expected complete AdamATan2/EMA state: {name}")
    payload = {"model": base_model, "optim": {"state": base_optim}}
    dcp.load(payload, storage_reader=reader)
    model_state.update({f"base.{k}": v for k, v in payload["model"].items()})
    optim_state["state"].update({f"base.{k}": v for k, v in payload["optim"]["state"].items()})
    model.load_state_dict(model_state, strict=True)
    set_optimizer_state_dict(model, optimizer, optim_state)


def resumed_continuation(spec, recipe, receipt, *, total_steps, seed):
    """Keep a migrated FBW run's provenance and absolute curriculum on resume.

    The caller restores its complete FBW checkpoint, rather than migrating the
    original native HRM archive again. Reject changed schedules before loading.
    """
    identity = recipe.get("continuation")
    if not isinstance(identity, dict) or recipe["architecture"]["arm"] != "hrm_fbw":
        raise ValueError("resume needs an existing HRM-to-FBW continuation")
    for key in ("mode", "preserve_optimizer", "preserve_ema", "curriculum"):
        if identity.get(key) != json.loads(json.dumps(spec.to_dict()[key])):
            raise ValueError(f"resume continuation differs: {key}")
    # Historical step receipts omit provenance; it is stored in recipe.json.
    # Their exact absolute schedule is still checked below. New receipts may
    # carry provenance and must agree when present.
    if "continuation" in receipt and receipt["continuation"] != identity:
        raise ValueError("checkpoint and recipe continuation provenance differ")
    if recipe["estimated_total_steps"] != total_steps:
        raise ValueError("resume continuation horizon differs")
    expected = json.loads(json.dumps(spec.pin(total_steps, seed).receipt()))
    if recipe.get("pass_schedule") != expected or receipt.get("pass_schedule") != expected:
        raise ValueError("resume continuation schedule differs")
    if receipt["step"] <= identity["source_step"]:
        raise ValueError("resume must follow the native source checkpoint")
    return dict(identity)


def prepare_continuation(spec, config, train_state, loader, world_size, revision):
    checkpoint, recipe, receipt = read_source(spec, config, world_size=world_size, revision=revision)
    if train_state.total_steps != recipe["estimated_total_steps"]:
        raise ValueError("dataset-derived horizon differs from checkpoint")
    dataset = loader.dataset
    if (getattr(loader, "_iterator", None) is not None or getattr(dataset, "_epoch", None) != 0
            or getattr(dataset, "_data", None) is not None):
        raise ValueError("continuation must set dataset epoch before workers/iteration start")
    epoch_path = Path(config.data.path) / f"epoch_{receipt['epoch']}"
    if not epoch_path.is_dir():
        raise FileNotFoundError(f"missing continuation epoch indices: {epoch_path}")
    restore_state(train_state.model, train_state.optim, checkpoint)
    dataset._epoch = receipt["epoch"]
    train_state.step = receipt["step"]
    train_state.model.pass_schedule = spec
    identity = {**spec.to_dict(), "checkpoint": str(checkpoint), "source_epoch": receipt["epoch"],
                "source_step": receipt["step"], "source_world_size": world_size,
                "source_recipe_sha256": hashlib.sha256((checkpoint.parents[1] / "recipe.json").read_bytes()).hexdigest(),
                "checkpoint_metadata_sha256": hashlib.sha256((checkpoint / ".metadata").read_bytes()).hexdigest(),
                "source_run_name": recipe["recipe"]["run_name"],
                "source_wandb_run_id": json.loads(
                    (checkpoint.parents[1] / "checkpoint_inventory.json").read_text()).get("wandb_run_id"),
                "data_epoch_index": receipt["epoch"], "rng_restored": False,
                "bit_exact_resume": False}
    return receipt, identity
