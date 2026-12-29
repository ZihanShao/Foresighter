"""Synchronous, exact-coverage reference validation through the training forward.

All FSDP ranks execute the same number of forwards, including padding rounds.
Padding forwards use real samples but contribute zero statistics. Model state,
RNGs, mode and ordinary parameters are restored before the next training update.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pack_rows(rows, capacity):
    packs, current, length = [], [], 0
    for row in rows:
        size = len(row["inputs"])
        if not 0 < size <= capacity:
            raise ValueError("Reference exceeds validation capacity; truncation is forbidden")
        if current and length + size > capacity:
            packs.append(current)
            current, length = [], 0
        current.append(row)
        length += size
    if current:
        packs.append(current)
    return packs


def rank_rounds(packs, rank, world):
    if not packs or not 0 <= rank < world:
        raise ValueError("Invalid validation rank or empty task")
    for offset in range(0, len(packs), world):
        index = offset + rank
        yield (packs[index], True) if index < len(packs) else (packs[0], False)


def batch_tensors(rows, capacity, device):
    inputs = torch.zeros(capacity, dtype=torch.long, device=device)
    labels = torch.full_like(inputs, -100)
    positions = torch.zeros_like(inputs)
    boundaries = [0]
    for row in rows:
        start, end = boundaries[-1], boundaries[-1] + len(row["inputs"])
        if end > capacity:
            raise ValueError("Packed references exceed capacity")
        inputs[start:end] = torch.tensor(row["inputs"], device=device)
        labels[start:end] = torch.tensor(row["labels"], device=device)
        positions[start:end] = torch.arange(end - start, device=device)
        boundaries.append(end)
    # Padded cu_seqlens follows the upstream convention; zero-length tail
    # sequences do not count toward exact accuracy.
    cu = torch.full((capacity,), boundaries[-1], dtype=torch.int32, device=device)
    cu[:len(boundaries)] = torch.tensor(boundaries, dtype=torch.int32, device=device)
    return {"inputs": inputs, "labels": labels, "position_ids": positions,
            "cu_seqlens": cu}, {"numseqs": len(rows), "total_seqlen": boundaries[-1],
                                  "max_seqlen_all": max(len(r["inputs"]) for r in rows)}


def make_batch(rows, capacity, device):
    from models.common import wrap_tensor
    from .attention import make_layout

    batch, info = batch_tensors(rows, capacity, device)
    mask, documents = make_layout(batch["cu_seqlens"], info["numseqs"],
                                 info["total_seqlen"], capacity, device=device)
    return batch | {"block_mask": mask, "documents": documents} | {
        k: wrap_tensor(torch.tensor(v)) for k, v in info.items()}


def reshard(model):
    # FSDP2 may retain full parameters after the final no-grad forward. Swaps
    # must always operate on shards and must invalidate full-weight caches.
    for module in reversed(list(model.modules())):
        method = getattr(module, "reshard", None)
        if callable(method):
            method()


def local(tensor):
    return tensor.to_local() if hasattr(tensor, "to_local") else tensor


@contextmanager
def ema_weights(model, optimizer):
    reshard(model)
    pairs = []
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        state = optimizer.state.get(parameter, {})
        if "param_ema" not in state:
            raise ValueError("EMA validation requires param_ema for every trainable parameter")
        target, source = local(parameter), local(state["param_ema"])
        if target.shape != source.shape:
            raise ValueError("EMA/local parameter shard shape mismatch")
        pairs.append((target, source))
    saved = []
    try:
        with torch.no_grad():
            for target, source in pairs:
                saved.append((target, target.detach().clone()))
                target.copy_(source)
        yield
    finally:
        reshard(model)
        with torch.no_grad():
            for target, original in saved:
                target.copy_(original)


@contextmanager
def validation_state(model, device):
    modes = [(m, m.training) for m in model.modules()]
    # Conditional Lookahead checkpointing adjusts these during forward.
    attributes = [(m, key, getattr(m, key)) for m in model.modules()
                  for key in ("gradient_checkpointing", "lookahead_config") if hasattr(m, key)]
    python_rng, numpy_rng = random.getstate(), np.random.get_state()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices), torch.no_grad():
            model.eval()
            yield
    finally:
        reshard(model)
        for module, training in modes:
            module.training = training
        for module, key, value in attributes:
            setattr(module, key, value)
        random.setstate(python_rng)
        np.random.set_state(numpy_rng)


class ReferenceValidator:
    def __init__(self, path, tokenizer_info, *, capacity=4096, weights="both"):
        self.path, self.capacity, self.weights = Path(path), capacity, weights
        if weights not in {"model", "ema", "both"}:
            raise ValueError("Unknown validation weight policy")
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        self.manifest_sha256 = sha(self.path / "manifest.json")
        if self.manifest["schema"] != "hrm-reference-v1":
            raise ValueError("Unknown reference suite schema")
        if sha(tokenizer_info["tokenizer_path"]) != self.manifest["tokenizer_sha256"]:
            raise ValueError("Training/reference tokenizer mismatch")
        for key in ("boq", "eoq", "eoa", "condition_mapping"):
            if tokenizer_info[key] != self.manifest["tokenizer_info"][key]:
                raise ValueError(f"Training/reference tokenizer protocol mismatch: {key}")
        self.packs = {}
        for task, entry in self.manifest["tasks"].items():
            file = self.path / entry["file"]
            if not file.resolve().is_relative_to(self.path.resolve()) or sha(file) != entry["sha256"]:
                raise ValueError("Reference task checksum mismatch")
            rows = json.loads(file.read_text())
            if (len(rows) != entry["examples"] or
                    len({r["source_index"] for r in rows}) != len(rows) or
                    [r["source_index"] for r in rows] != entry["selected_indices"]):
                raise ValueError("Reference task coverage mismatch")
            for row in rows:
                if (len(row["inputs"]) != len(row["labels"]) or
                        sum(t != -100 for t in row["labels"]) != row["response_tokens"] or
                        row["response_tokens"] < 1):
                    raise ValueError("Invalid reference labels")
            if sum(r["response_tokens"] for r in rows) != entry["response_tokens"]:
                raise ValueError("Reference token coverage mismatch")
            self.packs[task] = pack_rows(rows, capacity)

    def receipt(self):
        return {"suite": str(self.path.resolve()), "manifest_sha256": self.manifest_sha256,
                "weights": self.weights, "capacity": self.capacity,
                "examples": self.manifest["examples"], "teacher_forced": True,
                "tasks": {k: {"examples": v["examples"], "response_tokens": v["response_tokens"],
                              "packs": len(self.packs[k])} for k, v in self.manifest["tasks"].items()}}

    def run(self, model, optimizer, *, extra, arm, device, batch_factory=make_batch):
        rank, world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        started = time.monotonic()
        results = {}
        kinds = ("model", "ema") if self.weights == "both" else (self.weights,)
        from contextlib import nullcontext

        with validation_state(model, device):
            for kind in kinds:
                with ema_weights(model, optimizer) if kind == "ema" else nullcontext():
                    for task, packs in self.packs.items():
                        # CE sum / response count, correct / response count,
                        # exact examples / example count. Never average rank means.
                        totals = torch.zeros(6, dtype=torch.float64, device=device)
                        for rows, include in rank_rounds(packs, rank, world):
                            batch = batch_factory(rows, self.capacity, device)
                            if arm == "hrm":
                                batch.pop("documents", None)
                            _, _, metrics = model(carry=None, batch=batch, **extra)
                            nll = metrics["loss" if arm == "hrm" else "final_loss"]
                            if include:
                                totals += torch.stack([torch.as_tensor(x, device=device).double()
                                    for pair in (nll, metrics["accuracy"], metrics["exact_accuracy"])
                                    for x in pair])
                        if dist.is_initialized():
                            dist.all_reduce(totals)
                        ce, tokens, correct, acc_tokens, exact, examples = totals.tolist()
                        expected = self.manifest["tasks"][task]
                        if (tokens != expected["response_tokens"] or acc_tokens != tokens or
                                examples != expected["examples"]):
                            raise ValueError(f"Validation coverage mismatch: {task}: {totals.tolist()}")
                        if not torch.isfinite(totals).all():
                            raise FloatingPointError(f"Nonfinite validation metrics: {task}")
                        prefix = f"reference/{'ordinary' if kind == 'model' else 'ema'}/{task}"
                        results.update({f"{prefix}/nll": ce / tokens,
                                        f"{prefix}/accuracy": correct / tokens,
                                        f"{prefix}/exact_accuracy": exact / examples,
                                        f"{prefix}/response_tokens": int(tokens),
                                        f"{prefix}/examples": int(examples)})
        elapsed = torch.tensor(time.monotonic() - started, dtype=torch.float64, device=device)
        if dist.is_initialized():
            dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
        results["reference/seconds"] = elapsed.item()
        return results
