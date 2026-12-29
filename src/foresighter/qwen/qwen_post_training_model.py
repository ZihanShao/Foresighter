"""Post-refinement reuse of the previous forecast (Eq. 3.5)."""
from dataclasses import replace
import torch
from torch.utils.checkpoint import checkpoint

from .qwen_foresight import QwenForesightConfig
from .qwen_training_model import QwenTrainingModel


class QwenPostTrainingModel(QwenTrainingModel):
    def __init__(self, backbone, condition='FORESIGHT_POST', *,
                 activation_checkpointing=True, draft_chunk=256, foresight_config=None):
        if condition != 'FORESIGHT_POST':
            raise ValueError('Expected FORESIGHT_POST')
        config = foresight_config or replace(QwenForesightConfig(), fusion_position='post_refiner')
        if config.fusion_position != 'post_refiner':
            raise ValueError('POST requires post_refiner placement')
        # Reuse identical parameter creation/initialization. The legacy CPU
        # constructor accepts only PRE, so its construction-only config is PRE.
        # No forward runs there; restore the actual POST config immediately.
        super().__init__(backbone, 'FORESIGHT_PRE',
                         activation_checkpointing=activation_checkpointing,
                         draft_chunk=draft_chunk,
                         foresight_config=replace(config, fusion_position='pre_refiner'))
        self.condition = condition
        self.foresight_config = config

    def features(self, input_ids, valid, docs, enable_extension=True):
        if not enable_extension:
            return super().features(input_ids, valid, docs, enable_extension=False)
        if input_ids.device.type == 'cpu' and input_ids.shape[1] > 512:
            raise ValueError('CPU neural-model guard512')
        if input_ids.shape[1] > 32768:
            raise ValueError('The unchanged training data limit is32K')
        base = self.backbone.model
        embedding = base.embed_tokens(input_ids)
        hidden = embedding
        positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None].expand(input_ids.shape[0], -1)
        rope = base.rotary_emb(embedding, positions)
        memories = []
        for layer in base.layers:
            hidden, memory = self.call_layer(layer, hidden, rope, 'real')
            memories.append(memory)
        real = base.norm(hidden)
        soft = self.bounded_draft(real)

        def seed_fn(r, e):
            return self.a2_state(r) * torch.sigmoid(self.a2_embed(e))

        hyp = (checkpoint(seed_fn, real, soft, use_reentrant=False, preserve_rng_state=False)
               if self.activation_checkpointing and self.training else seed_fn(real, soft))
        hypothesis_rope = base.rotary_emb(embedding, positions + 1)
        for layer, memory in zip(base.layers, memories, strict=True):
            hyp, _ = self.call_layer(layer, hyp, hypothesis_rope, 'hyp', memory)
        raw_u = base.norm(hyp)

        def current_fuse(r, u):
            hn, un = self.fusion_norm_h(r), self.fusion_norm_u(u)
            return r + torch.sigmoid(self.fusion_gate(torch.cat((hn, un), -1))) * self.fusion_out(un)

        fused = (checkpoint(current_fuse, real, raw_u, use_reentrant=False, preserve_rng_state=False)
                 if self.activation_checkpointing and self.training else current_fuse(real, raw_u))
        for index in self.foresight_config.refiner_reuse:
            fused, _ = self.call_layer(base.layers[index], fused, rope, 'refine', memories[index])
        before_post = base.norm(fused)
        final = (checkpoint(self.previous_fusion, before_post, raw_u, embedding, valid, docs,
                            use_reentrant=False, preserve_rng_state=False)
                 if self.activation_checkpointing and self.training and torch.is_grad_enabled()
                 else self.previous_fusion(before_post, raw_u, embedding, valid, docs))
        return final, raw_u, {'raw_real': real, 'raw_u': raw_u,
                             'before_post': before_post, 'memories': memories,
                             'fusion_position': 'post_refiner'}
