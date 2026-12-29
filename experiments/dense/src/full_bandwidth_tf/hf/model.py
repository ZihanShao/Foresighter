from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from full_bandwidth_tf.policy import FeedbackConfig
from loop_transformer_backends.backbone_losses import next_token_loss, z_loss_enabled
from loop_transformer_backends.gate_diagnostics import gate_scope, record_gate

from .config import ModelConfig


@dataclass
class FullBandwidthOutput:
    logits: Tensor
    hidden_states: Tensor
    loss: Tensor | None = None
    ntp_loss: Tensor | None = None
    z_loss: Tensor | None = None
    pass_losses: tuple[Tensor, ...] = ()
    cache: Any | None = None


class LatentFeedbackGate(nn.Module):
    """The paper's Equation (4): ``W_U h_prev * sigmoid(W_G e_t)``."""

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.state_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.token_gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.token_norm = nn.RMSNorm(hidden_size, eps=eps)
        self.output_norm = nn.RMSNorm(hidden_size, eps=eps)

    def forward(self, previous_state: Tensor, token_embedding: Tensor) -> Tensor:
        token_embedding = self.token_norm(token_embedding)
        gate = torch.sigmoid(self.token_gate_proj(token_embedding))
        record_gate("fbw_input", gate)
        fused = self.state_proj(previous_state) * gate
        return self.output_norm(fused)


def build_huggingface_backbone(config: ModelConfig) -> nn.Module:
    """Build or load the sole Transformer backend used by this project."""
    if config.model_type == "full_bandwidth":
        if config.pretrained_model_name_or_path:
            raise ValueError(
                "The clean-room full_bandwidth trunk currently supports scratch "
                "initialization only"
            )
        from loop_transformer_backbones.paper2608_08888 import (
            FullBandwidthBackbone,
            FullBandwidthBackboneConfig,
        )

        return FullBandwidthBackbone(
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
        )
    try:
        from transformers import AutoConfig, AutoModelForCausalLM
    except ImportError as error:  # pragma: no cover - dependency metadata prevents this
        raise RuntimeError("Install the project with Hugging Face Transformers support") from error

    common: dict[str, Any] = {"trust_remote_code": config.trust_remote_code}
    if config.attn_implementation is not None:
        common["attn_implementation"] = config.attn_implementation

    if config.pretrained_model_name_or_path:
        if config.revision is not None:
            common["revision"] = config.revision
        return AutoModelForCausalLM.from_pretrained(
            config.pretrained_model_name_or_path,
            **common,
        )

    hf_config = AutoConfig.for_model(config.model_type, **config.hf_config_kwargs())
    return AutoModelForCausalLM.from_config(hf_config, **common)


class FullBandwidthTransformer(nn.Module):
    """Full-bandwidth recurrence around an unmodified Hugging Face causal LM.

    The wrapper owns only the feedback gate, multi-pass objective, prefix mixin,
    jitter, and decoding regimes. Embeddings, Transformer blocks, normalization,
    LM head, attention implementation, and KV cache all belong to ``backbone``.
    """

    def __init__(
        self,
        backbone: nn.Module,
        feedback_config: FeedbackConfig | None = None,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        self.feedback_config = feedback_config or FeedbackConfig()

        if not hasattr(backbone, "config"):
            raise TypeError("backbone must be a Hugging Face causal language model")
        if not hasattr(backbone, "get_input_embeddings"):
            raise TypeError("backbone must implement get_input_embeddings()")
        if not hasattr(backbone, "get_output_embeddings"):
            raise TypeError("backbone must implement get_output_embeddings()")

        embedding = backbone.get_input_embeddings()
        output_embedding = backbone.get_output_embeddings()
        if embedding is None or not hasattr(embedding, "weight"):
            raise ValueError("backbone has no usable input embedding")
        if output_embedding is None:
            raise ValueError("backbone has no causal-LM output head")

        hidden_size = int(embedding.weight.shape[-1])
        configured_hidden = getattr(backbone.config, "hidden_size", None)
        if configured_hidden is not None and int(configured_hidden) != hidden_size:
            raise ValueError("backbone hidden size does not match its token embedding")
        eps = float(
            getattr(
                backbone.config,
                "rms_norm_eps",
                getattr(
                    backbone.config,
                    "layer_norm_epsilon",
                    getattr(backbone.config, "layer_norm_eps", 1e-5),
                ),
            )
        )
        self.feedback = LatentFeedbackGate(hidden_size, eps)
        initializer_range = float(getattr(backbone.config, "initializer_range", 0.02))
        nn.init.normal_(self.feedback.state_proj.weight, mean=0.0, std=initializer_range)
        nn.init.normal_(self.feedback.token_gate_proj.weight, mean=0.0, std=initializer_range)
        self.feedback.to(device=embedding.weight.device, dtype=embedding.weight.dtype)

    @classmethod
    def from_model_config(
        cls,
        config: ModelConfig,
        feedback_config: FeedbackConfig | None = None,
    ) -> FullBandwidthTransformer:
        backbone = build_huggingface_backbone(config)
        if config.gradient_checkpointing:
            if not hasattr(backbone, "gradient_checkpointing_enable"):
                raise TypeError("selected Hugging Face backbone cannot enable checkpointing")
            backbone.gradient_checkpointing_enable()
        return cls(backbone, feedback_config)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        feedback_config: FeedbackConfig | None = None,
        **kwargs: Any,
    ) -> FullBandwidthTransformer:
        """Wrap a standard local or Hub ``AutoModelForCausalLM`` checkpoint."""
        from transformers import AutoModelForCausalLM

        return cls(
            AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs),
            feedback_config,
        )

    @property
    def config(self) -> Any:
        return self.backbone.config

    @property
    def token_embedding(self) -> nn.Module:
        """The HF-owned embedding module, exposed for diagnostics and optimizers."""
        return self.backbone.get_input_embeddings()

    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.parameters())

    def transformer_layers(self) -> tuple[nn.Module, ...]:
        """Return HF-declared block modules for composable FSDP2 wrapping."""
        class_names = set(getattr(self.backbone, "_no_split_modules", ()) or ())
        layers = tuple(
            module
            for module in self.backbone.modules()
            if module is not self.backbone and module.__class__.__name__ in class_names
        )
        if not layers:
            raise RuntimeError(
                "The selected HF model does not declare _no_split_modules; "
                "use DDP or add its decoder-layer class to the model integration."
            )
        return layers

    def logits_from_hidden(self, hidden: Tensor) -> Tensor:
        """Apply the HF output head (diagnostic helper; forward uses HF logits)."""
        output_embedding = self.backbone.get_output_embeddings()
        if output_embedding is None:
            raise RuntimeError("backbone has no output embedding")
        return output_embedding(hidden)

    def _run_backbone(
        self,
        inputs_embeds: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        cache: Any | None = None,
        use_cache: bool = False,
    ) -> tuple[Tensor, Tensor, Any | None]:
        kwargs: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "use_cache": use_cache,
            "output_hidden_states": True,
            "return_dict": True,
        }
        if cache is not None:
            kwargs["past_key_values"] = cache
        if self.config.model_type == "full_bandwidth":
            kwargs["segment_ids"] = segment_ids
        outputs = self.backbone(**kwargs)
        if outputs.hidden_states is None:
            raise RuntimeError("HF backbone did not return hidden states")
        hidden = outputs.hidden_states[-1]
        logits = outputs.logits
        if logits is None:
            raise RuntimeError("HF causal-LM backbone did not return logits")
        next_cache = outputs.past_key_values if use_cache else None
        return hidden, logits, next_cache

    @staticmethod
    def _loss_for_pass(
        logits: Tensor,
        labels: Tensor,
        attention_mask: Tensor | None,
        segment_ids: Tensor | None,
        labels_are_next_tokens: bool = False,
        compute_z_loss: bool = True,
    ) -> tuple[Tensor, Tensor]:
        return next_token_loss(
            logits, labels, attention_mask, segment_ids, labels_are_next_tokens,
            compute_z_loss=compute_z_loss,
        )

    def _feedback_inputs(
        self,
        hidden: Tensor,
        embeddings: Tensor,
        *,
        segment_ids: Tensor | None,
        prefix_lengths: Tensor | None,
        apply_prefix_mixin: bool,
        jitter_sigma: float,
        pass_number: int = 2,
        valid_mask: Tensor | None = None,
    ) -> Tensor:
        if jitter_sigma:
            hidden = hidden + torch.empty_like(hidden).uniform_(-jitter_sigma, jitter_sigma)
        shifted = torch.zeros_like(hidden)
        shifted[:, 1:] = hidden[:, :-1]

        batch, seq_len, _ = embeddings.shape
        use_plain = torch.zeros((batch, seq_len), dtype=torch.bool, device=embeddings.device)
        use_plain[:, 0] = True
        if segment_ids is not None:
            use_plain[:, 1:] |= segment_ids[:, 1:].ne(segment_ids[:, :-1])
        if apply_prefix_mixin:
            if prefix_lengths is None:
                if segment_ids is None:
                    prefix_lengths = torch.randint(
                        1, seq_len + 1, (batch,), device=embeddings.device
                    )
                else:
                    for batch_index in range(batch):
                        starts = torch.cat(
                            (
                                torch.zeros(
                                    1,
                                    dtype=torch.long,
                                    device=embeddings.device,
                                ),
                                torch.nonzero(
                                    segment_ids[batch_index, 1:]
                                    != segment_ids[batch_index, :-1],
                                    as_tuple=False,
                                ).flatten()
                                + 1,
                            )
                        )
                        ends = torch.cat(
                            (
                                starts[1:],
                                torch.tensor(
                                    [seq_len],
                                    dtype=torch.long,
                                    device=embeddings.device,
                                ),
                            )
                        )
                        for start, end in zip(starts.tolist(), ends.tolist()):
                            prefix = torch.randint(
                                1,
                                end - start + 1,
                                (),
                                device=embeddings.device,
                            ).item()
                            use_plain[batch_index, start : start + prefix] = True
            if prefix_lengths is not None:
                if prefix_lengths.shape != (batch,):
                    raise ValueError(
                        f"prefix_lengths must have shape {(batch,)}, got {prefix_lengths.shape}"
                    )
                positions = torch.arange(seq_len, device=embeddings.device).unsqueeze(0)
                use_plain |= positions < prefix_lengths.unsqueeze(1)
        mask = ~use_plain
        if valid_mask is not None:
            mask = mask & valid_mask.bool()
        with gate_scope("fbw_input", pass_number, mask):
            fused = self.feedback(shifted, embeddings)
        return torch.where(use_plain.unsqueeze(-1), embeddings, fused)

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
        *,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
        segment_ids: Tensor | None = None,
        num_passes: int = 1,
        prefix_lengths: Tensor | None = None,
        z_loss_coefficient: float = 0.0,
        jitter_sigma: float | None = None,
        apply_prefix_mixin: bool | None = None,
        labels_are_next_tokens: bool = False,
    ) -> FullBandwidthOutput:
        """Run the paper's parallel multi-pass objective without detaching passes."""
        compute_z_loss = z_loss_enabled(z_loss_coefficient)
        if num_passes < 1:
            raise ValueError("num_passes must be at least one")
        embeddings = self.token_embedding(input_ids)
        hidden, logits, _ = self._run_backbone(
            embeddings,
            attention_mask,
            position_ids=position_ids,
            segment_ids=segment_ids,
        )
        pass_ntp: list[Tensor] = []
        pass_z: list[Tensor] = []
        if labels is not None:
            ntp, z = self._loss_for_pass(
                logits,
                labels,
                attention_mask,
                segment_ids,
                labels_are_next_tokens,
                compute_z_loss=compute_z_loss,
            )
            pass_ntp.append(ntp)
            pass_z.append(z)

        sigma = self.feedback_config.jitter_sigma if jitter_sigma is None else jitter_sigma
        prefix_mixin = (
            self.feedback_config.prefix_mixin
            if apply_prefix_mixin is None
            else apply_prefix_mixin
        )
        for pass_index in range(1, num_passes):
            inputs = self._feedback_inputs(
                hidden,
                embeddings,
                segment_ids=segment_ids,
                prefix_lengths=prefix_lengths,
                apply_prefix_mixin=prefix_mixin,
                jitter_sigma=sigma if self.training else 0.0,
                pass_number=pass_index + 1,
                valid_mask=attention_mask,
            )
            hidden, logits, _ = self._run_backbone(
                inputs,
                attention_mask,
                position_ids=position_ids,
                segment_ids=segment_ids,
            )
            if labels is not None:
                ntp, z = self._loss_for_pass(
                    logits,
                    labels,
                    attention_mask,
                    segment_ids,
                    labels_are_next_tokens,
                    compute_z_loss=compute_z_loss,
                )
                pass_ntp.append(ntp)
                pass_z.append(z)

        if labels is None:
            return FullBandwidthOutput(logits=logits, hidden_states=hidden)

        if len(pass_ntp) == 1:
            ntp_loss = pass_ntp[0]
            z_loss = pass_z[0]
        else:
            weight = self.feedback_config.loss_weight
            ntp_loss = pass_ntp[0] + weight * torch.stack(pass_ntp[1:]).mean()
            z_loss = pass_z[0] + weight * torch.stack(pass_z[1:]).mean()
        loss = ntp_loss + z_loss_coefficient * z_loss
        return FullBandwidthOutput(
            logits=logits,
            hidden_states=hidden,
            loss=loss,
            ntp_loss=ntp_loss,
            z_loss=z_loss,
            pass_losses=tuple(pass_ntp),
        )

    def inference_pipeline(self):
        """Expose shared Fused inference while retaining this backbone's inner work."""
        from .inference import fused_pipeline

        return fused_pipeline(self)

    def prefill(
        self,
        input_ids: Tensor,
        *,
        feedback_passes: int = 0,
        attention_mask: Tensor | None = None,
    ) -> FullBandwidthOutput:
        """Prefill once (STANDARD/SOFT) or with feedback refinement (FUSED)."""
        if feedback_passes < 0:
            raise ValueError("feedback_passes cannot be negative")
        embeddings = self.token_embedding(input_ids)
        hidden, logits, cache = self._run_backbone(
            embeddings, attention_mask, use_cache=feedback_passes == 0
        )
        for pass_index in range(feedback_passes):
            inputs = self._feedback_inputs(
                hidden,
                embeddings,
                segment_ids=None,
                prefix_lengths=None,
                apply_prefix_mixin=False,
                jitter_sigma=0.0,
            )
            hidden, logits, cache = self._run_backbone(
                inputs,
                attention_mask,
                use_cache=pass_index == feedback_passes - 1,
            )
        return FullBandwidthOutput(
            logits=logits,
            hidden_states=hidden,
            cache=cache,
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: Tensor,
        *,
        max_new_tokens: int,
        mode: str = "soft",
        temperature: float = 0.0,
        eos_token_id: int | None = None,
        fused_prefill_passes: int = 1,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        """Generate with the paper's STANDARD, SOFT, or FUSED regimes."""
        mode = mode.lower()
        if mode not in {"standard", "soft", "fused"}:
            raise ValueError("mode must be one of: standard, soft, fused")
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens cannot be negative")
        if max_new_tokens == 0:
            return input_ids

        prefill_passes = fused_prefill_passes if mode == "fused" else 0
        result = self.prefill(
            input_ids,
            feedback_passes=prefill_passes,
            attention_mask=attention_mask,
        )
        cache = result.cache
        if cache is None:
            raise RuntimeError("HF prefill did not return a KV cache")
        hidden = result.hidden_states[:, -1:]
        next_logits = result.logits[:, -1]
        generated = input_ids
        finished = torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)

        for step in range(max_new_tokens):
            if temperature <= 0:
                token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                token = torch.multinomial(F.softmax(next_logits / temperature, dim=-1), 1)
            if eos_token_id is not None:
                token = torch.where(
                    finished.unsqueeze(1), torch.full_like(token, eos_token_id), token
                )
            generated = torch.cat((generated, token), dim=1)
            if eos_token_id is not None:
                finished |= token.squeeze(1).eq(eos_token_id)
            if step + 1 == max_new_tokens or finished.all():
                break

            token_embedding = self.token_embedding(token)
            inputs = (
                token_embedding if mode == "standard" else self.feedback(hidden, token_embedding)
            )
            if attention_mask is not None:
                attention_mask = torch.cat(
                    (
                        attention_mask,
                        torch.ones(
                            (attention_mask.shape[0], 1),
                            dtype=attention_mask.dtype,
                            device=attention_mask.device,
                        ),
                    ),
                    dim=1,
                )
            hidden, logits, cache = self._run_backbone(
                inputs,
                attention_mask=attention_mask,
                cache=cache,
                use_cache=True,
            )
            next_logits = logits[:, -1]
        return generated
