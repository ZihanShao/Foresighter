"""Original HRM prompt/EOS protocol with Lookahead K1 or shared-backbone R2."""
import torch

from .generation import PromptTokenizer, sample


class LookaheadEngine:
    def __init__(self, model, tokenizer, info, *, compile_decode=False, cache_storage="immutable"):
        if compile_decode:
            raise ValueError("Lookahead K1 uses eager cached inference; omit --compile-decode")
        self.model = model.eval()
        self.paired_feedback = model.core.lookahead_config.feedback_source == 'refined_pseudo'
        if self.paired_feedback and model.core.lookahead_config.num_passes < 2:
            raise ValueError('Paired feedback evaluation requires training with at least K2')
        self.pipeline = model.core.inference_pipeline(
            full_bandwidth=self.paired_feedback, cache_storage=cache_storage)
        self.cache_storage = self.pipeline.capabilities().get('cache_storage', cache_storage)
        self.tokenizer = PromptTokenizer(tokenizer, info)
        self.device = next(model.parameters()).device

    @torch.inference_mode()
    def generate_iter(self, prompts, *, batch_size=1, max_context=3072, max_tokens=None,
                      temperature=0.0, condition='synth,cot'):
        if batch_size < 1 or max_context < 2 or (max_tokens is not None and max_tokens < 1):
            raise ValueError('Invalid generation limits')
        if max_context > self.model.core.config.max_position_embeddings:
            raise ValueError('Requested context exceeds trained context')
        if self.paired_feedback:
            yield from self._generate_feedback_iter(
                prompts, condition=condition, max_tokens=max_tokens,
                temperature=temperature, max_context=max_context)
            return
        max_tokens = max_context if max_tokens is None else max_tokens
        for start in range(0, len(prompts), batch_size):
            rows, overflows = [], []
            for index in range(start, min(start + batch_size, len(prompts))):
                tokens = self.tokenizer.encode(prompts[index], condition)
                if len(tokens) >= max_context:
                    overflows.append((index, '', {'prompt_tokens': len(tokens),
                                                 'generated_tokens': 0, 'overflow': True}))
                else:
                    rows.append((index, tokens))
            if rows:
                width = max(len(tokens) for _, tokens in rows)
                ids = torch.zeros((len(rows), width), dtype=torch.long)
                mask = torch.zeros_like(ids, dtype=torch.bool)
                for row, (_, tokens) in enumerate(rows):
                    ids[row, :len(tokens)] = torch.tensor(tokens)
                    mask[row, :len(tokens)] = True
                prefill_kwargs = {"attention_mask": mask.to(self.device)}
                if self.cache_storage == "static":
                    prefill_kwargs["max_context"] = max_context
                state = self.pipeline.prefill(ids.to(self.device), **prefill_kwargs)
                generated = [[] for _ in rows]
                budgets = [min(max_tokens, max_context - len(tokens)) for _, tokens in rows]
                active = [True] * len(rows)
                for count in range(max(budgets)):
                    values = sample(state.next_logits, temperature).cpu().tolist()
                    for row, (index, tokens) in enumerate(rows):
                        if not active[row]:
                            continue
                        token = int(values[row])
                        generated[row].append(token)
                        if token == self.tokenizer.eos_id or count + 1 == budgets[row]:
                            active[row] = False
                            yield index, self.tokenizer.decode(generated[row]), {
                                'prompt_tokens': len(tokens), 'generated_tokens': len(generated[row]),
                                'overflow': False}
                    if not any(active):
                        break
                    state = self.pipeline.step(
                        torch.tensor(values, device=self.device, dtype=torch.long)[:, None], state,
                        attention_mask=torch.tensor(active, device=self.device)[:, None])
                del state
            yield from overflows

    def _generate_feedback_iter(self, prompts, *, condition, max_tokens, temperature, max_context):
        """Immutable fused fallback: unpadded single rows, preserving the task protocol."""
        for index, prompt in enumerate(prompts):
            tokens = self.tokenizer.encode(prompt, condition)
            if len(tokens) >= max_context:
                yield index, '', {'prompt_tokens': len(tokens), 'generated_tokens': 0, 'overflow': True}
                continue
            ids = torch.tensor([tokens], device=self.device, dtype=torch.long)
            state = self.pipeline.prefill(ids)
            generated = []
            budget = max_context - len(tokens)
            if max_tokens is not None:
                budget = min(max_tokens, budget)
            for count in range(budget):
                token = int(sample(state.next_logits, temperature).item())
                generated.append(token)
                if token == self.tokenizer.eos_id or count + 1 == budget:
                    break
                state = self.pipeline.step(torch.tensor([[token]], device=self.device), state)
            yield index, self.tokenizer.decode(generated), {
                'prompt_tokens': len(tokens), 'generated_tokens': len(generated), 'overflow': False}

    def generate(self, prompts, **kwargs):
        outputs = [''] * len(prompts)
        for index, text, _ in self.generate_iter(prompts, **kwargs):
            outputs[index] = text
        return outputs
