"""HRM-owned Lookahead adapter using the shared traversal and training policy."""

from torch import nn

from lookahead_tf.hf import training
from lookahead_tf.hf.attention import AttentionPlan
from lookahead_tf.hf.losses import PassLosses
from lookahead_tf.hf.model import LookaheadTransformer
from lookahead_tf.hf.refiner import LookaheadAuxiliaryFusion
from lookahead_tf.hf.state import resolve_metadata
from loop_transformer_backbones.hrm_text import HRMRMSNorm

from .lookahead_backbone import (
    HRMExternalRefiner, HRMLatentRefiner, HRMSelfRefiner,
    LookaheadHRMBackbone, LookaheadHRMCycleBackbone,
)
from .model import aligned_targets, validate_resume


class MatchedLookahead(LookaheadTransformer):
    def __init__(self, config):
        super().__init__(config.model, config.lookahead)
        self.saved_config = config.to_dict()

    def _build_backbone(self, config):
        policy = self.lookahead_config
        if (config.backbone_profile != "hrm_text"
                or (policy.refiner_memory and not policy.refiner_memory_only)
                or policy.refiner_variant not in {"R0", "R1"} or policy.refiner_activation != "swiglu"
                or policy.refiner_intermediate_size not in (None, config.intermediate_size)):
            raise ValueError("HRM requires same-width SwiGLU R0 or paired R1 refiners")
        backbone = (LookaheadHRMCycleBackbone if config.backbone_layout == "hrm_cycle"
                    else LookaheadHRMBackbone)
        return backbone(config), nn.Linear

    def _build_refinement(self, config):
        if self.lookahead_config.refiner_variant == "R1":
            return None, nn.ModuleList(
                HRMLatentRefiner(config)
                for _ in range(self.lookahead_config.num_refiner_layers)
            )
        fusion = LookaheadAuxiliaryFusion(
            config, self.lookahead_config,
            operators=(nn.Linear, lambda width: HRMRMSNorm(config.rms_norm_eps)),
        )
        block = HRMSelfRefiner if self.lookahead_config.refiner_memory_only else HRMExternalRefiner
        refiner = nn.ModuleList(block(config) for _ in range(self.lookahead_config.num_refiner_layers))
        return fusion, refiner

    def validate_checkpoint_config(self, saved):
        validate_resume(self.saved_config, saved)

    def forward(self, input_ids, labels=None, *, attention_mask=None, position_ids=None,
                segment_ids=None, z_loss_coefficient=0.0):
        metadata = resolve_metadata(input_ids, attention_mask, position_ids, segment_ids)
        plan = AttentionPlan(metadata, self.lookahead_config.attention_backend)
        losses = None if labels is None else PassLosses(
            aligned_targets(labels, metadata), self.lookahead_config.num_passes,
            self.lookahead_config.feedback_loss_weight, z_loss_coefficient,
        )
        output = training.parallel_forward(
            self, self.get_input_embeddings()(input_ids), plan, losses,
            output_intermediate_states=False,
        )
        if losses is not None:
            losses.attach(output)
            normalizer = (1 + self.lookahead_config.feedback_loss_weight
                          if self.lookahead_config.num_passes > 1 else 1.0)
            output.loss_sum = output.loss_sum / normalizer
            output.loss = output.loss / normalizer
            output.ntp_loss = output.ntp_loss / normalizer
            output.final_ce = output.pass_losses[-1]
        return output
