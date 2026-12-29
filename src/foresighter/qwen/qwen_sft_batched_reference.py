"""Full-vocabulary reference scores with bounded feature/projection batching.

Preserve the frozen candidates, target spans, single causal shift and candidate
normalization. These are independent unpacked examples, never packed documents.
"""
import torch
import torch.nn.functional as F


def _slots(length, device):
    return (length + 127) // 128 * 128 if device.type == 'cuda' else length


@torch.no_grad()
def reference_scores_batch(model, rows, *, max_slots=8192, max_sequences=16, projection_chunk=256):
    if not rows or max_slots < 1 or max_sequences < 1 or projection_chunk < 1:
        raise ValueError('Nonempty rows and positive bounded work sizes required')
    device = next(model.parameters()).device
    candidates = []
    for row_index, row in enumerate(rows):
        if not row['reference_candidates'] or not row['gold_indices']:
            raise ValueError('Missing frozen reference candidates or gold indices')
        for candidate_index, candidate in enumerate(row['reference_candidates']):
            ids, start, end = candidate['input_ids'], candidate['target_start'], candidate['target_end']
            if not 1 <= start < end <= len(ids) or len(ids) > 32768:
                raise ValueError('Invalid reference target span/context')
            candidates.append((row_index, candidate_index, candidate))
    candidates.sort(key=lambda item: -len(item[2]['input_ids']))
    groups, pending = [], []
    for item in candidates:
        trial_length = max(len(x[2]['input_ids']) for x in pending + [item])
        if pending and (len(pending) >= max_sequences or
                        _slots(trial_length, device) * (len(pending) + 1) > max_slots):
            groups.append(pending)
            pending = []
        pending.append(item)
    if pending:
        groups.append(pending)
    loss_by_candidate = {}
    projection_batches = effective_inputs = processed_slots = 0
    for group in groups:
        length = max(len(item[2]['input_ids']) for item in group)
        slots = _slots(length, device)
        ids = torch.zeros(len(group), slots, device=device, dtype=torch.long)
        valid = torch.zeros_like(ids, dtype=torch.bool)
        for index, (_, _, candidate) in enumerate(group):
            tokens = candidate['input_ids']
            ids[index, :len(tokens)] = torch.tensor(tokens, device=device)
            valid[index, :len(tokens)] = True
            effective_inputs += len(tokens)
        hidden = model.features(ids, valid, torch.zeros_like(ids))[0]
        states, targets, counts = [], [], []
        for index, (_, _, candidate) in enumerate(group):
            start, end = candidate['target_start'], candidate['target_end']
            states.append(hidden[index, start - 1:end - 1])
            targets.extend(candidate['input_ids'][start:end])
            counts.append(end - start)
        states = torch.cat(states)
        targets = torch.tensor(targets, device=device, dtype=torch.long)
        token_losses = torch.empty(len(targets), device=device, dtype=torch.float32)
        for offset in range(0, len(targets), projection_chunk):
            logits = F.linear(states[offset:offset + projection_chunk], model.backbone.lm_head.weight)
            token_losses[offset:offset + projection_chunk] = F.cross_entropy(
                logits.float(), targets[offset:offset + projection_chunk], reduction='none')
            projection_batches += 1
        # One transfer of all candidate sums per bounded feature group.
        sums = torch.stack([part.sum() for part in token_losses.split(counts)]).tolist()
        for item, loss, count in zip(group, sums, counts, strict=True):
            loss_by_candidate[item[0], item[1]] = (loss, count)
        processed_slots += len(group) * slots
    results = []
    for row_index, row in enumerate(rows):
        values = [loss_by_candidate[row_index, i] for i in range(len(row['reference_candidates']))]
        sums, counts = [x[0] for x in values], [x[1] for x in values]
        means = [loss / count for loss, count in values]
        gold = min(row['gold_indices'], key=lambda i: (means[i], sums[i]))
        result = {'loss_sum': sums[gold], 'target_tokens': counts[gold],
                  'candidate_loss_sums': sums, 'candidate_target_tokens': counts,
                  'reference_gold_index': gold}
        if row['task_type'] == 'multiple_choice':
            normalized = means if row['candidate_normalization'] == 'mean' else sums
            predicted = min(range(len(sums)), key=lambda i: normalized[i])
            result.update(choice_predicted_index=predicted, choice_correct=predicted in row['gold_indices'],
                          candidate_normalization=row['candidate_normalization'])
        results.append(result)
    return results, {'candidate_sequences': len(candidates), 'feature_batches': len(groups),
                     'effective_input_tokens': effective_inputs, 'input_token_slots': processed_slots,
                     'vocab_projection_batches': projection_batches, 'full_vocabulary': True,
                     'causal_target_shift': 1, 'packing': False}
