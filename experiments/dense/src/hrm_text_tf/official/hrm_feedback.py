"""Outer FBW passes around the unchanged, pinned upstream H2/L3 HRM."""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from full_bandwidth_tf.hf.model import LatentFeedbackGate
from loop_transformer_backends.gate_diagnostics import gate_scope

from .config import HRMFeedback


class FeedbackSourceProjection(nn.Linear):
    """Fuse cycle outputs, initially selecting final H2 without consuming RNG."""

    def reset_parameters(self):
        with torch.no_grad():
            self.weight.zero_()
            self.weight[:, -self.out_features:].copy_(torch.eye(
                self.out_features, device=self.weight.device, dtype=self.weight.dtype))


class HRMFeedbackLM(nn.Module):
    def __init__(self, base, shape, pass_schedule=None, seed=0):
        super().__init__()
        self.base = base  # Upstream LMHead, with its original HRM/embedding/readout.
        shape = HRMFeedback(shape.num_passes, getattr(shape, "feedback_sources", ("H2",)))
        self.num_passes = shape.num_passes
        self.feedback_sources = shape.feedback_sources
        self.pass_schedule = pass_schedule
        self.seed = seed
        self.pinned_schedule = None
        width = base.model.hidden_size
        self.feedback = LatentFeedbackGate(width, eps=1e-6)
        for projection in (self.feedback.state_proj, self.feedback.token_gate_proj):
            nn.init.normal_(projection.weight, std=width ** -0.5)
        self.feedback_source_proj = None
        if len(self.feedback_sources) > 1:
            if (base.model.H_cycles, base.model.L_cycles) != (2, 3):
                raise ValueError("cycle feedback sources require the native H2/L3 recurrence")
            self.feedback_source_proj = FeedbackSourceProjection(
                len(self.feedback_sources) * width, width, bias=False)

    def run_core(self, inputs, *, bp_steps, cache=None, collect_feedback=True, **seq_info):
        """Return separate H2 readout and projected feedback states.

        The opt-in recurrence mirrors the pinned native forward exactly. Calling
        the existing L/H modules keeps block compilation, nonreentrant activation
        checkpointing and FSDP intact; no hooks or persistent activation buffers.
        """
        core = self.base.model
        if self.feedback_source_proj is None or not collect_feedback:
            _, hidden = core(None, inputs, bp_steps=bp_steps, cache=cache, **seq_info)
            return hidden, hidden
        high, low = inputs, core.zL_init
        h_bp = min(core.H_cycles, bp_steps - 1)
        l_bp = bp_steps - h_bp
        selected = []
        for i in range(core.H_cycles):
            for k in range(i * core.L_cycles, (i + 1) * core.L_cycles):
                with torch.set_grad_enabled(torch.is_grad_enabled()
                                            and k >= core.H_cycles * core.L_cycles - l_bp):
                    low = core.L_level(low, high, **seq_info,
                                       cache=cache["L"][k] if cache is not None else None)
                if f"L{k + 1}" in self.feedback_sources:
                    selected.append(low)
            with torch.set_grad_enabled(torch.is_grad_enabled() and i >= core.H_cycles - h_bp):
                high = core.H_level(high, low, **seq_info,
                                    cache=cache["H"][i] if cache is not None else None)
            if f"H{i + 1}" in self.feedback_sources:
                selected.append(high)
        feedback = self.feedback_source_proj(
            torch.cat(selected, dim=-1).to(self.feedback_source_proj.weight.dtype))
        return high, feedback.to(high.dtype)

    def pin_training_horizon(self, total_steps):
        if self.pass_schedule is not None:
            pinned = self.pass_schedule.pin(total_steps, self.seed)
            if self.pinned_schedule is not None and pinned != self.pinned_schedule:
                raise ValueError("cannot change the pinned pass schedule horizon")
            self.pinned_schedule = pinned

    def schedule_receipt(self):
        return None if self.pinned_schedule is None else self.pinned_schedule.receipt()

    def bp_plan(self, passes, bp_steps):
        if type(passes) is not int or not 1 <= passes <= self.num_passes:
            raise ValueError("active_passes must be between 1 and maximum K")
        full = self.base.model.H_cycles * (self.base.model.L_cycles + 1)
        if type(bp_steps) is not int or not 2 <= bp_steps <= full:
            raise ValueError("invalid HRM inner BP step count")
        if passes == 1:
            return (bp_steps,)
        # Earlier passes retain at least BP5; the final pass records every call.
        return (max(5, bp_steps),) * (passes - 1) + (full,)

    def bp_receipt(self, passes, bp_steps):
        return {f"pass_{i + 1}_bp_steps": depth
                for i, depth in enumerate(self.bp_plan(passes, bp_steps))}

    def compute_train_extra_args(self, train_state):
        extra = self.base.model.compute_train_extra_args(train_state)
        passes, stage = self.num_passes, 0
        if self.pass_schedule is not None:
            if self.pinned_schedule is None or train_state.total_steps != self.pinned_schedule.total_steps:
                raise ValueError("pin the unchanged training horizon before selecting passes")
            passes, stage = self.pinned_schedule.select(train_state.step - 1)
        return {**extra, "active_passes": passes, "pass_stage": stage,
                "forward_blocks": 126 * passes,
                **self.bp_receipt(passes, extra["bp_steps"])}

    def forward(self, carry, batch, *, active_passes=None, bp_steps=2, **unused):
        if carry is not None:
            raise ValueError("HRM FBW does not carry state between batches")
        if self.training and self.pass_schedule is not None and active_passes is None:
            raise ValueError("scheduled training requires active_passes from the training step")
        passes = self.num_passes if active_passes is None else active_passes
        bp_plan = self.bp_plan(passes, bp_steps)
        embeddings = self.base.embed_tokens(batch["inputs"])
        documents = batch["documents"]
        starts = torch.cat((torch.ones_like(documents[:1], dtype=torch.bool),
                            documents[1:] != documents[:-1]))
        valid = torch.arange(embeddings.shape[0], device=embeddings.device) < int(batch["total_seqlen"].value)
        starts = starts | ~valid
        seq_info = {k: v for k, v in batch.items() if k not in {"inputs", "labels", "documents"}}
        labels = batch["labels"].long()
        count = labels.ne(-100).sum()
        divisor = count.float()
        if dist.is_initialized():
            dist.all_reduce(divisor, op=dist.ReduceOp.AVG)
        weights = [1.0] if passes == 1 else [0.5] + [0.5 / (passes - 1)] * (passes - 1)
        loss_sum = embeddings.new_zeros((), dtype=torch.float32)
        metrics = {}
        feedback_hidden = embeddings
        for index, weight in enumerate(weights):
            inputs = embeddings
            if index:
                previous = torch.cat((torch.zeros_like(feedback_hidden[:1]), feedback_hidden[:-1]), dim=0)
                with gate_scope("fbw_input", index + 1, valid & ~starts):
                    fused = self.feedback(previous, embeddings)
                inputs = torch.where(starts[:, None], embeddings, fused)
            # Native forward resets z_L; no detach is added between outer passes.
            hidden, feedback_hidden = self.run_core(
                inputs, bp_steps=bp_plan[index], collect_feedback=index + 1 < passes, **seq_info)
            logits = self.base.lm_head(hidden)
            ce = F.cross_entropy(logits.float(), labels, ignore_index=-100, reduction="sum")
            loss_sum = loss_sum + weight * ce
            metrics[f"pass_{index + 1}_loss"] = (ce.detach(), count)
        with torch.no_grad():
            correct = logits.argmax(-1).eq(labels) & labels.ne(-100)
            unique_documents, sequence_ids = torch.unique_consecutive(documents, return_inverse=True)
            counts = torch.zeros((2, unique_documents.numel()), dtype=torch.int64,
                                 device=labels.device)
            counts.scatter_add_(1, sequence_ids.expand(2, -1),
                                torch.stack((labels.ne(-100), correct)).long())
            supervised, matched = counts
            sequence_valid = supervised > 0
            metrics.update(loss=(loss_sum.detach(), count), final_loss=(ce.detach(), count),
                           accuracy=(correct.sum(), count),
                           exact_accuracy=(((matched == supervised) & sequence_valid).sum(),
                                           sequence_valid.sum()))
        return None, loss_sum / divisor.clamp_min(1), metrics


def install_builder(official, args, shape, pass_schedule=None):
    def create_model_and_carry(config, metadata, local_batch_size):
        from models.transformer import TransformerBlock

        model_cfg = config.arch.model_dump() | metadata.model_dump() | config.data.model_dump()
        model_cls = official.load_model_class(config.arch.name)
        head_cls = official.load_model_class(config.arch.head)
        with torch.device("cuda"):
            base = head_cls(model_cls(model_cfg), model_cfg)
            model = HRMFeedbackLM(base, shape, pass_schedule, config.seed)
        dtype = getattr(torch, config.fwd_bwd_dtype)
        for buffer in model.buffers():
            dist.broadcast(buffer, src=0)
        # The trainer's existing upstream TransformerBlock patch handles compile/checkpointing.
        if getattr(args, "hrm_fsdp_grouping", "block") == "block":
            for block in model.modules():
                if isinstance(block, TransformerBlock):
                    official.apply_fsdp(block, dtype)
        official.apply_fsdp(model, dtype)
        optimizer = official.AdamATan2(
            model.parameters(), lr=torch.tensor(0.0, device="cpu"),
            betas=(config.beta1, config.beta2), weight_decay=config.weight_decay, ema=config.ema,
        )
        return model, None, optimizer

    official.create_model_and_carry = create_model_and_carry
