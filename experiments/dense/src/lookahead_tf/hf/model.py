"""Parallel Look-ahead training and vanilla control, sharing operators with decoding."""

from __future__ import annotations

from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.profiler import record_function
from torch.utils.checkpoint import checkpoint

from lookahead_tf.policy import LookaheadConfig, validate_mode
from loop_transformer_backbones.kv_cache import AppendKV
from loop_transformer_backbones.paper2608_08888 import FullBandwidthBackboneConfig
from loop_transformer_backends.gate_diagnostics import gate_subscope

from . import decoding, training
from .attention import AttentionPlan
from .backbone import LookaheadBackbone
from .config import ModelConfig
from .refiner import (
    LookaheadAuxiliaryFusion,
    LookaheadFeedbackGate,
    LookaheadLatentRefinerBlock,
    LookaheadMemoryRefinerBlock,
    LookaheadRefinerBlock,
    ResidualPseudoInitializer,
)
from .state import LookaheadCache, LookaheadOutput, PassOutput, RealKVBank


class LookaheadTransformer(nn.Module):
    def __init__(
        self, config: ModelConfig, lookahead_config: LookaheadConfig | None = None
    ) -> None:
        super().__init__()
        config = replace(config)
        self.config = config
        self.lookahead_config = replace(lookahead_config or LookaheadConfig())
        if self.lookahead_config.refiner_variant == "R2":
            raise ValueError("R2 uses hrm_text_tf.official.r2.SharedHRMLookahead, not a separate-refiner model")
        # Execution option, enabled explicitly by a qualified training adapter.
        self.a2_embedding_bag = False
        self.compile_a2_mix = False
        # Execution-only: batch independent branches into one pseudo traversal.
        # Keep the sequential reference as the default and for memory-limited runs.
        self.batch_pseudo_candidates = False
        if (
            self.lookahead_config.mode == "parallel"
            and self.lookahead_config.attention_backend == "triton"
            and config.attention_dropout
        ):
            raise ValueError("Triton pseudo attention requires attention_dropout=0")
        if self.lookahead_config.pseudo_initializer == "A2" and (
            self.lookahead_config.pseudo_top_k > config.vocab_size
        ):
            raise ValueError("pseudo_top_k must not exceed the active vocabulary size")
        self.cache_layer_indices = self.lookahead_config.cache_layers(self.kv_bank_depth)
        self.backbone, linear_type = self._build_backbone(config)
        self.backbone.gradient_checkpointing = config.gradient_checkpointing
        self.feedback = LookaheadFeedbackGate(
            config.hidden_size, linear_type=linear_type,
            normalize_embedding=self.lookahead_config.normalize_feedback_embedding,
            normalize_output=self.lookahead_config.normalize_feedback_output,
            carry_pseudo=self.lookahead_config.feedback_source == "refined_pseudo",
            eps=config.rms_norm_eps,
        )
        initializer = self.lookahead_config.pseudo_initializer
        self.pseudo_adapter = (
            linear_type(config.hidden_size, config.hidden_size, bias=False) if initializer == "A0"
            else ResidualPseudoInitializer(config, linear_type=linear_type) if initializer == "A1"
            else None
        )
        self.auxiliary_fusion, self.refiner = self._build_refinement(self.backbone.config)
        for module in (
            self.feedback.state_proj,
            self.feedback.token_gate_proj,
            self.pseudo_adapter,
        ):
            if module is not None:
                if isinstance(module, ResidualPseudoInitializer):
                    for projection in (module.down_proj, module.up_proj):
                        nn.init.normal_(projection.weight, std=config.initializer_range)
                else:
                    nn.init.normal_(module.weight, std=config.initializer_range)
        self.register_load_state_dict_pre_hook(self._validate_ablation_state)
        self.configure_training_mode(self.lookahead_config.mode)

    @property
    def kv_bank_depth(self):
        # Recurrent backbones emit one bank per invocation, even when physical
        # layer weights are tied. Sequential backbones have one bank per layer.
        return getattr(self.config, "backbone_forward_blocks", self.config.num_hidden_layers)

    def _build_backbone(self, config):
        """Construction hook for architecture-owned adapters; traversal stays shared."""
        if config.backbone_profile == "paper2604_vanilla":
            from loop_transformer_backbones.paper2604_21106.torch.block import PaperLinear

            from .paper_backbone import LookaheadPaperBackbone

            return LookaheadPaperBackbone(config), PaperLinear
        if config.backbone_profile != "fbt2608":
            raise ValueError("Unknown Look-ahead backbone_profile")
        return LookaheadBackbone(
            FullBandwidthBackboneConfig(
                vocab_size=config.vocab_size,
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                num_hidden_layers=config.num_hidden_layers,
                num_attention_heads=config.num_attention_heads,
                num_key_value_heads=config.num_key_value_heads,
                max_position_embeddings=config.max_position_embeddings,
                sliding_window=config.paper_sliding_window,
                full_attention_interval=config.paper_full_attention_interval,
                rope_theta=config.rope_theta,
                rms_norm_eps=config.rms_norm_eps,
                initializer_range=config.initializer_range,
                attention_dropout=config.attention_dropout,
                tie_word_embeddings=config.tie_word_embeddings,
            )
        ), nn.Linear

    def _build_refinement(self, config):
        """Construct fusion and refiner modules in their original RNG order."""
        policy = self.lookahead_config
        two_slots = policy.refiner_variant == "R1"
        fusion = None if two_slots else LookaheadAuxiliaryFusion(config, policy)
        block_type = LookaheadLatentRefinerBlock if two_slots else LookaheadRefinerBlock
        if policy.refiner_memory:
            block_type = LookaheadMemoryRefinerBlock
        refiner = nn.ModuleList(block_type(config, policy) for _ in range(policy.num_refiner_layers))
        return fusion, refiner

    @classmethod
    def from_model_config(
        cls,
        config: ModelConfig,
        lookahead_config: LookaheadConfig | None = None,
    ) -> LookaheadTransformer:
        return cls(config, lookahead_config)

    def configure_training_mode(self, mode: str) -> None:
        """Set the training recipe before optimizer/distributed-wrapper construction."""
        self.lookahead_config = replace(self.lookahead_config, mode=validate_mode(mode))
        for module in (self.feedback, self.pseudo_adapter, self.auxiliary_fusion, self.refiner):
            if module is not None:
                module.requires_grad_(mode == "parallel")

    def get_input_embeddings(self) -> nn.Module:
        return self.backbone.get_input_embeddings()

    def pack_feedback_states(self, hidden: Tensor, pseudo: Tensor) -> Tensor:
        """Retain the readout and raw pseudo output; never a refined R1 second slot."""
        if self.lookahead_config.feedback_source == "refined_pseudo":
            return torch.cat((hidden, pseudo), dim=-1)
        return hidden

    def feedback_from_states(self, states: Tensor, embeddings: Tensor) -> Tensor:
        """Temporal feedback accepts D or 2D carry and always emits a D input."""
        paired = self.lookahead_config.feedback_source == "refined_pseudo"
        width = self.config.hidden_size
        if states.shape[-1] != width * (2 if paired else 1):
            raise ValueError("Temporal feedback state width does not match feedback_source")
        if paired:
            hidden, pseudo = states.split(width, dim=-1)
            return self.feedback(hidden, embeddings, previous_pseudo=pseudo)
        return self.feedback(states, embeddings)

    def get_output_embeddings(self) -> nn.Module:
        return self.backbone.get_output_embeddings()

    def transformer_layers(self) -> tuple[nn.Module, ...]:
        return (*self.backbone.layers, *self.refiner)

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def validate_checkpoint_config(self, saved_config):
        from lookahead_tf.policy import validate_architecture_resume
        if not isinstance(saved_config, dict) or "lookahead" not in saved_config:
            policy = self.lookahead_config
            if not (policy.normalize_feedback_embedding or policy.normalize_feedback_output
                    or policy.refiner_memory or policy.feedback_source != "refined") and (
                policy.pseudo_initializer, policy.refiner_variant, policy.draft_loss_weight
            ) == (
                "A0", "R0", 0.0
            ):
                return  # Historical raw default weights; tensor-key checks still apply.
            raise ValueError("Nondefault Look-ahead resume requires saved policy metadata")
        saved = LookaheadConfig(**saved_config["lookahead"])
        layers = self.kv_bank_depth
        saved_indices = saved.cache_layers(layers)
        validate_architecture_resume(
            replace(saved, cache_layer_indices=saved_indices or None),
            replace(self.lookahead_config, cache_layer_indices=self.cache_layer_indices or None),
        )

    def validate_execution_device(self, device):
        if self.lookahead_config.refiner_variant == "R1" and device.type != "cpu":
            if device.type != "cuda" or self.lookahead_config.attention_backend == "sdpa":
                raise RuntimeError("R1 accelerator execution requires CUDA with fused sdpa_auto or triton")

    @staticmethod
    def _validate_ablation_state(module, state, prefix, local_metadata, strict,
                                  missing_keys, unexpected_keys, error_msgs):
        # Even strict=False must not silently leave new architecture parameters
        # random. Explicit transfer requires constructing a complete target dict.
        names = ("pseudo_adapter.", "auxiliary_fusion.", "refiner.",
                 "feedback.token_norm.", "feedback.output_norm.", "feedback.pseudo_state_proj.")
        expected = {prefix + k: v.shape for k, v in module.state_dict().items()
                    if k.startswith(names)}
        supplied = {k: v.shape for k, v in state.items()
                    if k.startswith(tuple(prefix + n for n in names))}
        if expected != supplied:
            error_msgs.append(
                "Look-ahead architecture mismatch: initializer/refiner keys or shapes differ; "
                "use an explicit weight-transfer plan and a new optimizer/run"
            )

    def _pseudo_candidates(self, tentative: Tensor, *, telemetry: dict | None = None,
                           draft_logits: Tensor | None = None):
        # Hard indices have no derivative; selected scores, embeddings and both
        # existing feedback projections retain their ordinary gradient paths.
        logits = (self.get_output_embeddings()(tentative) if draft_logits is None
                  else draft_logits)[..., :self.config.vocab_size]
        temperature = self.lookahead_config.pseudo_temperature
        # Keep FP32 selection (including its historical tie handling), but do
        # not retain a full-vocabulary FP32 gradient for the hard top-k. Gather
        # the selected original logits before casting/scaling the live scores.
        with torch.no_grad():
            scaled = logits.float()
            if temperature != 1.0:
                scaled = scaled / temperature
            indices = scaled.topk(self.lookahead_config.pseudo_top_k, dim=-1).indices
        values = logits.gather(-1, indices).float() / temperature
        probabilities = values.softmax(dim=-1)
        if telemetry is not None:
            telemetry["retained_probability_mass"] = (
                values.logsumexp(-1) - scaled.logsumexp(-1)
            ).exp().detach()
        return indices, probabilities

    def pseudo_inputs(self, tentative: Tensor, *, telemetry: dict | None = None,
                      draft_logits: Tensor | None = None) -> Tensor:
        """The historical single-traversal input; branching uses pseudo_states."""
        if self.lookahead_config.pseudo_candidate_mode == "independent":
            raise ValueError("independent pseudo candidates require pseudo_states, not one mixed input")
        if self.pseudo_adapter is not None:
            return self.pseudo_adapter(tentative)
        indices, probabilities = self._pseudo_candidates(
            tentative, telemetry=telemetry, draft_logits=draft_logits)
        if self.compile_a2_mix:
            if self.a2_embedding_bag:
                raise ValueError("compile_a2_mix and a2_embedding_bag are mutually exclusive")
            from .embedding_mix import compiled_a2_embedding_mix

            mixed = compiled_a2_embedding_mix(
                dynamic=getattr(self, "compile_dynamic_packs", False),
            )(self.get_input_embeddings(), indices, probabilities)
        elif self.a2_embedding_bag:
            from .embedding_mix import weighted_embedding_sum

            mixed = weighted_embedding_sum(self.get_input_embeddings(), indices, probabilities)
        else:
            embeddings = self.get_input_embeddings()(indices)
            mixed = (probabilities.to(embeddings.dtype).unsqueeze(-1) * embeddings).sum(dim=-2)
        return self.feedback(tentative, mixed)

    def pseudo_states(self, tentative: Tensor, bank: RealKVBank, plan: AttentionPlan,
                      *, telemetry: dict | None = None,
                      draft_logits: Tensor | None = None) -> Tensor:
        """Predict independent candidates, then mix their output latents.

        All candidates read the same real prefix and root-local HRM low state.
        Only the aggregate enters fusion/refinement and the pseudo-future loss.
        No candidate KV or recurrent low state is passed to another candidate.
        """
        # HRM-cycle consumes this differentiable scratch handoff on each pseudo
        # call. Keep the real value alive across candidates, then release it.
        has_low_state = hasattr(self.backbone, "_real_low")
        real_low = getattr(self.backbone, "_real_low", None)

        def run(inputs):
            if has_low_state:
                self.backbone._real_low = real_low
            # Static decoding reserves one scratch slot; fork its cursor on
            # EVERY traversal so candidates never append to a sibling's prefix.
            branch_bank = RealKVBank(tuple(
                pair.scratch_branch() if isinstance(pair, AppendKV) else pair
                for pair in bank.layers
            ))
            return self.backbone.pseudo_sequence(inputs, branch_bank, plan)

        try:
            if self.lookahead_config.pseudo_candidate_mode == "soft_embedding":
                return run(self.pseudo_inputs(
                    tentative, telemetry=telemetry, draft_logits=draft_logits))
            if self.a2_embedding_bag:
                raise ValueError("a2_embedding_bag requires soft_embedding candidate mode")
            indices, probabilities = self._pseudo_candidates(
                tentative, telemetry=telemetry, draft_logits=draft_logits)
            if self.batch_pseudo_candidates and self.lookahead_config.pseudo_top_k > 1:
                if self.training and self.config.attention_dropout:
                    raise ValueError("batched pseudo candidates require attention_dropout=0 in training")
                return self._batched_pseudo_states(
                    tentative, bank, plan, indices, probabilities, real_low)
            aggregate = None
            for candidate in range(self.lookahead_config.pseudo_top_k):
                embedding = self.get_input_embeddings()(indices[..., candidate])
                pseudo = run(self.feedback(tentative, embedding))
                # Accumulate reduced-precision branch outputs in FP32. Preserve
                # double precision for numerical checks; probabilities stay live.
                dtype = torch.float64 if pseudo.dtype == torch.float64 else torch.float32
                weighted = pseudo.to(dtype) * probabilities[..., candidate, None].to(dtype)
                aggregate = weighted if aggregate is None else aggregate + weighted
            return aggregate.to(pseudo.dtype)
        finally:
            if has_low_state:
                self.backbone._real_low = None

    def _batched_pseudo_states(self, tentative, bank, plan, indices, probabilities, real_low):
        """Fold [batch, candidate] into one batch; never share writable scratch KV.

        Prefix copies and the real-low carry stay attached to autograd, so their
        gradients sum over candidates. Static decoding reads only each cursor's
        valid prefix, leaving the persistent allocation and cursor untouched.
        """
        batch, length, candidates = indices.shape
        embedding = self.get_input_embeddings()(
            indices.transpose(1, 2).reshape(batch * candidates, length))
        inputs = self.feedback(tentative.repeat_interleave(candidates, dim=0), embedding)
        layers = []
        for pair in bank.layers:
            prefix = ((pair.key[:, :, :pair.length], pair.value[:, :, :pair.length])
                      if isinstance(pair, AppendKV) else pair)
            layers.append(tuple(t.repeat_interleave(candidates, dim=0) for t in prefix))
        if real_low is not None:
            self.backbone._real_low = real_low.repeat_interleave(candidates, dim=0)
        pseudo = self.backbone.pseudo_sequence(
            inputs, RealKVBank(tuple(layers)), plan.repeat_batch(candidates))
        pseudo = pseudo.reshape(batch, candidates, length, pseudo.shape[-1])
        dtype = torch.float64 if pseudo.dtype == torch.float64 else torch.float32
        weighted = pseudo.to(dtype) * probabilities.transpose(1, 2).unsqueeze(-1).to(dtype)
        return weighted.sum(dim=1).to(pseudo.dtype)

    @property
    def refiner_execution_depth(self):
        # Recurrent applications share modules but need distinct prefix caches.
        return len(self.refiner) * getattr(self.config, "refiner_repeats", 1)

    def refine(
        self, tentative: Tensor, pseudo: Tensor, bank: RealKVBank, plan: AttentionPlan,
        *, trace: dict | None = None, remove_pseudo: bool = False,
        return_all_slots: bool = False,
        past_refiner_key_values=None, use_cache: bool = False,
    ):
        """Return state/RMS; use_cache additionally returns optional refiner K/V."""
        self_only = self.lookahead_config.refiner_memory_only
        if not self_only and len(bank.layers) != self.kv_bank_depth:
            raise ValueError("Refiner real-bank depth must match the backbone execution depth")
        memory = self.lookahead_config.refiner_memory
        if past_refiner_key_values is not None and (
            not memory or len(past_refiner_key_values) != self.refiner_execution_depth
        ):
            raise ValueError("refiner memory cache does not match the configured architecture")
        updated = []
        two_slots = self.lookahead_config.refiner_variant == "R1"
        if two_slots:
            state = torch.stack((tentative, pseudo), dim=2).flatten(1, 2)
            correction = tentative.new_zeros(tentative.shape[:2])
            layout = plan.get("latent_refiner", block_first_to_second=remove_pseudo)
            positions = plan.metadata.positions[:, layout.roots]
            positions = positions + torch.arange(1, 3, device=state.device).repeat(
                tentative.shape[1]
            )
        else:
            with record_function("lookahead/fusion"):
                state, correction = self.auxiliary_fusion(tentative, pseudo)
                if remove_pseudo:
                    state, correction = tentative, torch.zeros_like(correction)
            layout = plan.get("refiner")
            positions = plan.metadata.positions[:, layout.roots]
            if trace is not None:
                trace["post_fusion"] = state
        for execution_index in range(self.refiner_execution_depth):
            block_index = execution_index % len(self.refiner)
            block = self.refiner[block_index]
            # A self-only refiner is independent of the real-bank object and
            # receives no external K/V argument, even during checkpoint replay.
            layer_index = None if self_only else self.cache_layer_indices[block_index]
            external_kv = () if self_only else (bank.layers[layer_index],)
            with record_function(f"lookahead/refiner_{execution_index}/bank_{layer_index}"):
                kwargs = {"position_ids": positions, "layout": layout}
                if memory:
                    kwargs.update(
                        past_key_value=(None if past_refiner_key_values is None
                                        else past_refiner_key_values[execution_index]),
                        use_cache=use_cache,
                    )
                if (
                    self.lookahead_config.checkpoint_refiner
                    and self.training
                    and torch.is_grad_enabled()
                ):
                    state = checkpoint(
                        block, state, *external_kv, use_reentrant=False, **kwargs
                    )
                else:
                    state = block(state, *external_kv, **kwargs)
                if memory and use_cache:
                    state, block_cache = state
                    updated.append(block_cache)
            if trace is not None:
                trace[f"block_{execution_index + 1}"] = state[:, ::2] if two_slots else state
        result = (state[:, ::2] if two_slots and not return_all_slots else state), correction
        return (*result, tuple(updated) if memory else None) if use_cache else result

    def validate_refiner_cache(self, cache, *, active=True):
        """Do not silently continue a prefix computed with a different memory graph."""
        if cache is None:
            return
        expected = self.lookahead_config.refiner_memory and active
        saved = cache.refiner_key_values
        if cache.refiner_memory_only != self.lookahead_config.refiner_memory_only:
            raise ValueError("refiner memory cache attention mode changed")
        if expected and (saved is None or len(saved) != self.refiner_execution_depth):
            raise ValueError("missing or incomplete refiner memory cache")
        if not expected and saved is not None:
            raise ValueError("unexpected refiner memory cache for this execution path")

    def sequence_pass(self, inputs: Tensor, plan: AttentionPlan, *,
                      trace: dict | None = None, reuse_draft_logits: bool = False) -> PassOutput:
        """One complete real → pseudo → fusion → three-block pass, with fresh banks."""
        with record_function("lookahead/real"):
            tentative, bank = self.backbone(inputs, plan=plan)
        with record_function("lookahead/pseudo"), gate_subscope("pseudo_input"):
            # A2 and draft supervision use the same head and real states. Keep
            # this tensor local to the pass, with both gradient paths intact.
            draft_logits = (self.get_output_embeddings()(tentative)
                            if reuse_draft_logits and self.lookahead_config.pseudo_initializer == "A2"
                            else None)
            pseudo = self.pseudo_states(
                tentative, bank, plan, telemetry=trace, draft_logits=draft_logits)
        state, correction = self.refine(
            tentative, pseudo, bank, plan, trace=trace, return_all_slots=True
        )
        two_slots = self.lookahead_config.refiner_variant == "R1"
        hidden = state[:, ::2] if two_slots else state
        return PassOutput(
            hidden_states=hidden,
            tentative_states=tentative,
            pseudo_states=pseudo,
            real_bank=bank,
            correction_rms=correction,
            refined_pseudo_states=state[:, 1::2] if two_slots else None,
            draft_logits=draft_logits,
        )

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        mode: str | None = None,
        labels_are_next_tokens: bool = False,
        z_loss_coefficient: float = 0.0,
        output_intermediate_states: bool = False,
        evaluation_diagnostics: bool = False,
    ) -> LookaheadOutput:
        """K parallel passes or vanilla; see training.py for scheduling and losses.

        Full pass snapshots are opt-in and retain their autograd graphs. This API
        accepts no persistent cache; use decode/prefill for no-grad recurrence.
        """
        return training.forward(
            self,
            input_ids,
            labels,
            attention_mask=attention_mask,
            position_ids=position_ids,
            segment_ids=segment_ids,
            mode=mode,
            labels_are_next_tokens=labels_are_next_tokens,
            z_loss_coefficient=z_loss_coefficient,
            output_intermediate_states=output_intermediate_states,
            evaluation_diagnostics=evaluation_diagnostics,
        )

    def inference_pipeline(self, *, full_bandwidth=True, cache_storage="immutable"):
        """Select fused outer feedback, or the plain-embedding K1 training pass."""
        if cache_storage not in {"immutable", "static"}:
            raise ValueError("Unknown inference cache storage")
        if cache_storage == "static":
            if full_bandwidth:
                raise ValueError("Static cache storage is available only for plain-embedding K1")
            from .k1_static_inference import StaticK1Inference

            return StaticK1Inference(self)
        if not full_bandwidth:
            from .k1_inference import K1Inference

            return K1Inference(self)
        from .inference import fused_pipeline

        return fused_pipeline(self)

    def decode(
        self,
        input_ids: Tensor,
        *,
        cache: LookaheadCache | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        mode: str | None = None,
        readout_intervention: str = "none",
    ) -> LookaheadOutput:
        """No-grad recurrence over new tokens; only real KV and latest H persist."""
        return decoding.decode(
            self,
            input_ids,
            cache=cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
            segment_ids=segment_ids,
            mode=mode,
            readout_intervention=readout_intervention,
        )

    def prefill(
        self,
        input_ids: Tensor,
        *,
        cache: LookaheadCache | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        mode: str | None = None,
        readout_intervention: str = "none",
    ) -> LookaheadOutput:
        """Process a prompt with the same no-grad recurrence used by decode."""
        return self.decode(
            input_ids,
            cache=cache,
            attention_mask=attention_mask,
            position_ids=position_ids,
            segment_ids=segment_ids,
            mode=mode,
            readout_intervention=readout_intervention,
        )

    def generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int,
        mode: str | None = None,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        temperature: float = 0.0,
        eos_token_id: int | None = None,
        readout_intervention: str = "none",
    ) -> Tensor:
        """No-grad prompt processing followed by greedy or sampled continuation."""
        return decoding.generate(
            self,
            input_ids,
            max_new_tokens=max_new_tokens,
            mode=mode,
            attention_mask=attention_mask,
            position_ids=position_ids,
            segment_ids=segment_ids,
            temperature=temperature,
            eos_token_id=eos_token_id,
            readout_intervention=readout_intervention,
        )


__all__ = ["LookaheadCache", "LookaheadOutput", "LookaheadTransformer"]
