"""Additive equal-length greedy batching over the frozen Qwen SFT cache.

No packing or new padding convention is introduced. Completed rows are removed
before consuming their final predicted token, preserving the serial EOS ledger.
An optional caller-supplied scoring function receives each generated string.
"""
from collections import defaultdict

import torch

from .qwen_sft_generation import CachedQwenSFT


class SelectableQwenCache(CachedQwenSFT):
    @torch.no_grad()
    def subset(self, rows):
        """Return independent selected/reordered state; never mutate this cache."""
        if not self.usable:
            raise ValueError('Cannot select from an unusable cache')
        rows = tuple(int(index) for index in rows)
        if not rows or len(set(rows)) != len(rows) or any(index < 0 or index >= self.batch for index in rows):
            raise ValueError('Require unique in-range surviving rows')
        indices = torch.tensor(rows, device=self.last_hidden.device, dtype=torch.long)

        def select(value):
            if value is None:
                return None
            if value.shape[0] != self.batch:
                raise ValueError('Cache tensor has an unexpected leading batch dimension')
            return value.index_select(0, indices)

        selected = type(self)(self.model, max_context=self.max_context)
        selected.real = [{name: select(value) for name, value in memory.items()} for memory in self.real]
        selected.query_history = {site: select(value) for site, value in self.query_history.items()}
        selected.previous_raw_u = select(self.previous_raw_u)
        selected.last_hidden = select(self.last_hidden)
        selected.last_raw_u = select(self.last_raw_u)
        selected.length, selected.batch, selected.usable = self.length, len(rows), True
        return selected


def exact_length_batches(entries, maximum_batch):
    """Group existing question entries without changing their IDs or contents.

Each entry is ``(task, original_index, request_row)``. Shard membership is
decided by the caller using the unchanged original index modulo eight rule.
"""
    if not isinstance(maximum_batch, int) or not 1 <= maximum_batch <= 16:
        raise ValueError('Only bounded batches of1..16 are supported')
    groups = defaultdict(list)
    for entry in entries:
        length = len(entry[2]['generation_input_ids'])
        if length < 1:
            raise ValueError('Empty generation prompt')
        groups[length].append(entry)
    for length in sorted(groups, reverse=True):
        items = groups[length]
        for start in range(0, len(items), maximum_batch):
            yield items[start:start + maximum_batch]


@torch.no_grad()
def generate_equal_length(model, rows, generation, tokenizer, *, scorer=None):
    """Generate unchanged per-request outputs plus explicit batch accounting."""
    if not rows or len(rows) > 16:
        raise ValueError('Require1..16 requests')
    lengths = [len(row['generation_input_ids']) for row in rows]
    if min(lengths) < 1 or len(set(lengths)) != 1:
        raise ValueError('Exact-length, nonempty, unpacked prompts are required')
    maximum = generation['max_new_tokens']
    if not isinstance(maximum, int) or maximum < 1:
        raise ValueError('Positive fixed generation limit required')
    if lengths[0] + maximum - 1 > generation['max_total_tokens']:
        raise ValueError('Request plus consumed generation would exceed context')
    device = next(model.parameters()).device
    cache = SelectableQwenCache(model, max_context=generation['max_total_tokens'])
    ids = torch.tensor([row['generation_input_ids'] for row in rows], device=device, dtype=torch.long)
    logits = cache.prefill(ids)
    active = list(range(len(rows)))
    outputs = [[] for _ in rows]
    stopped = [False] * len(rows)
    ledger = [None] * len(rows)
    stops = set(generation['stop_token_ids'])
    compactions = consumed = rounds = 0
    for position in range(maximum):
        # One host synchronization for all live greedy decisions, instead of
        # one synchronization per token for every independently run request.
        chosen = logits.argmax(-1).tolist()
        rounds += 1
        keep = []
        for index, (original, token) in enumerate(zip(active, chosen, strict=True)):
            outputs[original].append(token)
            stopped[original] = token in stops
            if stopped[original] or position + 1 == maximum:
                ledger[original] = cache.length
            else:
                keep.append(index)
        if not keep:
            break
        if len(keep) != len(active):
            cache = cache.subset(keep)
            compactions += 1
        active = [active[index] for index in keep]
        next_ids = torch.tensor([[chosen[index]] for index in keep], device=device, dtype=torch.long)
        consumed += len(keep)
        logits = cache.append(next_ids)
    results = []
    for index, row in enumerate(rows):
        assert ledger[index] == lengths[index] + len(outputs[index]) - 1
        text = tokenizer.decode(outputs[index], skip_special_tokens=False)
        score = scorer(row, text, truncated=not stopped[index]) if scorer else None
        results.append({'output_ids': outputs[index], 'text': text, 'output_tokens': len(outputs[index]),
                        'stopped_on_native_marker': stopped[index],
                        'committed_cache_positions': ledger[index],
                        'pending_final_token': outputs[index][-1], 'score': score})
    assert consumed == sum(len(tokens) - 1 for tokens in outputs)
    return results, {'batch_size': len(rows), 'prompt_length': lengths[0],
                     'effective_prefill_tokens': sum(lengths),
                     'consumed_decode_token_positions': consumed,
                     'generated_output_tokens': sum(map(len, outputs)),
                     'greedy_decision_rounds': rounds, 'cache_row_compactions': compactions,
                     'inactive_dummy_token_positions': 0}
