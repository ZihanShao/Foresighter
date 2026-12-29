"""Native causal generation preserving the pinned HRM prompt/EOS protocol."""
from __future__ import annotations

import torch
from tokenizers import Tokenizer


class PromptTokenizer:
    def __init__(self, path, info):
        self.raw = Tokenizer.from_file(str(path))
        self.info = info
        self.eos_id = self.raw.token_to_id(info['eoa'])
        if self.eos_id != 11:
            raise ValueError('Expected original HRM response terminator ID11')

    def encode(self, prompt, condition):
        tags = ''.join(self.info['condition_mapping'][c] for c in condition.split(','))
        text = self.info['boq'] + tags + prompt.strip() + self.info['eoq']
        return self.raw.encode(text, add_special_tokens=False).ids

    def decode(self, tokens):
        if tokens and tokens[-1] == self.eos_id:
            tokens = tokens[:-1]
        # Upstream tokenizer.decode defaults to retaining special tokens.
        return self.raw.decode(tokens, skip_special_tokens=False)


def sample(logits, temperature):
    if temperature < 1e-5:
        return logits.argmax(-1)
    scaled = logits.float() / temperature
    noise = torch.rand_like(scaled).clamp_min(torch.finfo(scaled.dtype).tiny)
    return (scaled - torch.log(-torch.log(noise))).argmax(-1)


def last_logits(model, inputs, positions, cache=None, lengths=None):
    embedding = model.embed_tokens(inputs)
    extra = {} if cache is None else {'cache': cache, 'cache_lengths': lengths}
    _, hidden = model.model(None, embedding, position_ids=positions, **extra)
    return model.lm_head(hidden[:, -1:])[:, -1]


class NativeEngine:
    def __init__(self, model, tokenizer, info, *, compile_decode=False):
        self.model = model.eval()
        self.tokenizer = PromptTokenizer(tokenizer, info)
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self.compile_decode = compile_decode
        self._decode = self._decode_impl
        if compile_decode:
            self._decode = torch.compile(self._decode_impl, dynamic=False,
                                         options={'emulate_precision_casts': True})

    def _decode_impl(self, last, lengths, cache):
        return last_logits(self.model, last[:, None], lengths[:, None], cache, lengths)

    @torch.inference_mode()
    def generate_iter(self, prompts, *, batch_size=8, max_context=3072, max_tokens=None,
                      temperature=0.0, condition='synth,cot'):
        if batch_size < 1 or max_context < 2 or (max_tokens is not None and max_tokens < 1):
            raise ValueError('Invalid generation limits')
        if max_context > self.model.model.H_level.core.rotary_emb.cos_cached.shape[0]:
            raise ValueError('Requested context exceeds trained RoPE buffers')
        max_tokens = max_context if max_tokens is None else max_tokens
        encoded = [self.tokenizer.encode(p, condition) for p in prompts]
        # Original MCQ protocol predicts exactly one token. No KV cache is
        # needed for that single forward; this is the same causal prefill.
        if max_tokens == 1:
            for index, tokens in enumerate(encoded):
                if len(tokens) >= max_context:
                    yield index, '', {'prompt_tokens': len(tokens), 'generated_tokens': 0, 'overflow': True}
                    continue
                inputs = torch.tensor(tokens, device=self.device, dtype=torch.long)[None]
                logits = last_logits(self.model, inputs, torch.arange(len(tokens), device=self.device))
                token = int(sample(logits, temperature)[0])
                yield index, self.tokenizer.decode([token]), {'prompt_tokens': len(tokens), 'generated_tokens': 1, 'overflow': False}
            return
        from torch.utils._pytree import tree_map
        cache = self.model.create_cache(max_batch_size=batch_size, max_seq_len=max_context,
                                        dtype=self.dtype, device=self.device)
        lengths = torch.zeros(batch_size, dtype=torch.int32, device=self.device)
        last = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        active = [None] * batch_size
        generated = [[] for _ in range(batch_size)]
        budgets = [0] * batch_size
        next_prompt = 0
        while True:
            for slot in range(batch_size):
                if active[slot] is not None:
                    continue
                while next_prompt < len(encoded):
                    index = next_prompt
                    next_prompt += 1
                    tokens = encoded[index]
                    if len(tokens) >= max_context:
                        yield index, '', {'prompt_tokens': len(tokens), 'generated_tokens': 0, 'overflow': True}
                        continue
                    inputs = torch.tensor(tokens, device=self.device, dtype=torch.long)[None]
                    slot_cache = tree_map(lambda x, slot=slot: x[slot:slot + 1], cache)
                    logits = last_logits(self.model, inputs, torch.arange(len(tokens), device=self.device), slot_cache, 0)
                    token = int(sample(logits, temperature)[0])
                    lengths[slot] = len(tokens)
                    last[slot] = token
                    generated[slot] = [token]
                    budgets[slot] = min(max_tokens, max_context - len(tokens))
                    if token == self.tokenizer.eos_id or budgets[slot] == 1:
                        yield index, self.tokenizer.decode([token]), {'prompt_tokens': len(tokens), 'generated_tokens': 1, 'overflow': False}
                        # Match upstream: do not refill the slot again until
                        # the next prefill phase.
                    else:
                        active[slot] = index
                    break
            if not any(x is not None for x in active):
                if next_prompt >= len(encoded):
                    break
                continue
            logits = self._decode(last, lengths, cache)
            last.copy_(sample(logits, temperature))
            lengths.add_(1).clamp_max_(max_context - 1)
            values = last.cpu().tolist()
            for slot, index in enumerate(active):
                if index is None:
                    continue
                generated[slot].append(values[slot])
                if values[slot] == self.tokenizer.eos_id or len(generated[slot]) >= budgets[slot]:
                    yield index, self.tokenizer.decode(generated[slot]), {
                        'prompt_tokens': len(encoded[index]), 'generated_tokens': len(generated[slot]), 'overflow': False}
                    active[slot] = None
        del cache

    def generate(self, prompts, **kwargs):
        outputs = [''] * len(prompts)
        for index, text, _ in self.generate_iter(prompts, **kwargs):
            outputs[index] = text
        return outputs
