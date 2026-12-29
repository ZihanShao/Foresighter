"""Plain PyTorch vanilla trunk using the same paper operators as Megatron."""

from types import SimpleNamespace

import torch
from torch import nn

from ..initialization import initialize_weight
from ..layers import PaperFinalNorm, PaperRMSNorm
from .block import PaperBlock, PaperLinear


class PaperLMHead(PaperLinear):
    def __init__(self, config):
        allocated = config.padded_vocab_size or config.vocab_size
        super().__init__(config.hidden_size, allocated, bias=False)
        self.vocab_size = config.vocab_size

    def forward(self, inputs):
        logits = super().forward(inputs)[..., :self.vocab_size].float()
        return 15.0 * torch.tanh(logits / 15.0)


class PaperBackbone(nn.Module):
    """Embedding norm → paper blocks → recurrent/final norms → cropped softcap head."""

    def __init__(self, config, *, layer_type=PaperBlock):
        super().__init__()
        self.config = config
        self.embed_tokens = nn.Embedding(config.padded_vocab_size or config.vocab_size, config.hidden_size)
        self.norm_emb = PaperRMSNorm(config, config.hidden_size, config.rms_norm_eps)
        self.layers = nn.ModuleList(layer_type(config, i) for i in range(config.num_hidden_layers))
        self.norm = PaperFinalNorm(config, config.hidden_size, config.rms_norm_eps)
        self.lm_head = PaperLMHead(config)
        self.gradient_checkpointing = config.gradient_checkpointing
        for module in self.modules():
            if isinstance(module, PaperRMSNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, (nn.Linear, nn.Embedding)):
                role = ("embedding" if module is self.embed_tokens else
                        "output" if module is self.lm_head else "matrix")
                initialize_weight(module.weight, role)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def prepare_inputs(self, inputs):
        return self.norm_emb(inputs)

    def forward(self, input_ids, *, position_ids=None, attention_mask=None, segment_ids=None):
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(input_ids)
        hidden = self.prepare_inputs(self.embed_tokens(input_ids))
        for layer in self.layers:
            hidden = layer(hidden, position_ids=position_ids, attention_mask=attention_mask,
                           segment_ids=segment_ids)
        hidden = self.norm(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden), hidden_states=hidden)
