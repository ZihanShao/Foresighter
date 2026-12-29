"""Look-ahead layouts around the shared vanilla paper2604 backbone."""

from functools import partial

from loop_transformer_backbones.paper2604_21106.torch.backbone import PaperBackbone
from loop_transformer_backbones.paper2604_21106.torch.block import PaperBlock

from .attention import attend
from .backbone import LookaheadPasses


class LookaheadPaperBlock(PaperBlock):
    def forward(
        self, inputs, *, position_ids, attention_mask, segment_ids,
        past_key_value=None, use_cache=False,
    ):
        return self.forward_cached(
            inputs, position_ids=position_ids,
            attention_operator=partial(attend, layout=attention_mask),
            past_key_value=past_key_value, use_cache=use_cache,
        )


class LookaheadPaperBackbone(LookaheadPasses, PaperBackbone):
    def __init__(self, config):
        super().__init__(config, layer_type=LookaheadPaperBlock)

    def attention_window(self, layer):
        return None
