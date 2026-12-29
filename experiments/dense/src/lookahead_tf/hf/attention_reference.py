"""Small, deliberately literal CPU oracle for R1 joint-prefix/local attention.

Not a production path: loops over roots and materializes tiny selected prefixes.
Production geometry concatenates a single bank and all slots, with an exact mask.
"""

import math

import torch


def latent_attention_reference(
    query,
    real_key,
    real_value,
    local_key,
    local_value,
    metadata,
    roots,
    *,
    block_first_to_second=False,
):
    if query.device.type != "cpu" or metadata.length > 256 or roots.numel() > 256:
        raise ValueError(
            "R1 literal reference is restricted to small CPU cases (<=256 roots/tokens)"
        )
    if query.shape[2] != 2 * roots.numel():
        raise ValueError("R1 requires two queries per root")
    if local_key.shape[2] != query.shape[2] or local_value.shape != local_key.shape:
        raise ValueError("R1 requires a fresh pair of local K/V per root")
    groups = query.shape[1] // real_key.shape[1]
    batches = []
    for batch in range(query.shape[0]):
        heads = []
        for head in range(query.shape[1]):
            rows = []
            for pair, root_tensor in enumerate(roots):
                root = int(root_tensor)
                for slot in range(2):
                    q = query[batch, head, 2 * pair + slot]
                    if not metadata.valid[batch, root]:
                        rows.append(q * 0)
                        continue
                    allowed = [
                        i
                        for i in range(root + 1)
                        if metadata.valid[batch, i]
                        and metadata.documents[batch, i] == metadata.documents[batch, root]
                    ]
                    locals_ = [2 * pair, 2 * pair + 1]
                    if block_first_to_second and slot == 0:
                        locals_ = locals_[:1]
                    key = torch.cat(
                        (
                            real_key[batch, head // groups, allowed],
                            local_key[batch, head // groups, locals_],
                        )
                    )
                    value = torch.cat(
                        (
                            real_value[batch, head // groups, allowed],
                            local_value[batch, head // groups, locals_],
                        )
                    )
                    weights = ((key @ q) / math.sqrt(q.numel())).softmax(0)
                    rows.append(weights @ value)
            heads.append(torch.stack(rows))
        batches.append(torch.stack(heads))
    return torch.stack(batches)
