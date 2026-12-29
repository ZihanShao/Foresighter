"""Opt-in, local final-pass interventions; never replace upstream FBW states.

Returns token CE and paired document sums, not vocabulary logits. Use a declared
practical margin and paired document resampling before making redundancy claims.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def local_diagnostics(model, result, plan, targets, trace):
    head = model.get_output_embeddings()
    states = {"draft": result.tentative_states, **trace, "final": result.hidden_states}
    mass = states.pop("retained_probability_mass", None)
    states["local_draft_bypass"] = result.tentative_states
    if "post_fusion" in states:
        states["local_blocks_bypass"] = states["post_fusion"]
    states["local_no_pseudo"], _ = model.refine(
        result.tentative_states,
        result.pseudo_states,
        result.real_bank,
        plan,
        remove_pseudo=True,
    )
    ce = {
        name: targets.terms(head(state), compute_z_loss=False)[0].detach()
        for name, state in states.items()
    }
    # Supporting telemetry is opt-in and chunked: no full draft/final vocabulary
    # tensors are kept on the output or accumulated across chunks.
    length = targets.valid.shape[1]
    draft = result.tentative_states[:, :length].reshape(-1, result.tentative_states.shape[-1])
    final = result.hidden_states[:, :length].reshape_as(draft)
    entropy, kl, draft_prediction, final_prediction = [], [], [], []
    for start in range(0, draft.shape[0], 256):
        draft_logp = head(draft[start : start + 256]).float().log_softmax(-1)
        final_logp = head(final[start : start + 256]).float().log_softmax(-1)
        probability = draft_logp.exp()
        entropy.append(-(probability * draft_logp).sum(-1))
        kl.append((probability * (draft_logp - final_logp)).sum(-1))
        draft_prediction.append(draft_logp.argmax(-1))
        final_prediction.append(final_logp.argmax(-1))

    def shaped(chunks):
        return (
            torch.cat(chunks).reshape_as(targets.valid)
            if chunks
            else torch.empty_like(targets.valid, dtype=torch.float32)
        )

    draft_mistake = shaped(draft_prediction).ne(targets.targets) & targets.valid
    final_mistake = shaped(final_prediction).ne(targets.targets) & targets.valid
    documents = []
    for batch in range(targets.valid.shape[0]):
        for document in plan.metadata.documents[batch, : targets.valid.shape[1]].unique():
            mask = targets.valid[batch] & plan.metadata.documents[
                batch, : targets.valid.shape[1]
            ].eq(document)
            if not mask.any():
                continue
            sums = {name: values[batch, mask].sum() for name, values in ce.items()}
            documents.append(
                {
                    "batch": batch,
                    "document": int(document),
                    "tokens": mask.sum(),
                    "ce_sums": sums,
                    "downstream_gain": (sums["draft"] - sums["final"]) / mask.sum(),
                }
            )
    return {
        "kind": "local_fixed_upstream_final_pass",
        "ce_per_token": ce,
        "valid_targets": targets.valid.detach(),
        "documents": documents,
        "retained_probability_mass": mass,
        "draft_entropy": shaped(entropy),
        "draft_final_kl": shaped(kl),
        "draft_mistake": draft_mistake,
        "corrected_error": draft_mistake & ~final_mistake,
        "introduced_error": ~draft_mistake & final_mistake,
        "normalized_hidden_change": (
            (final - draft).float().norm(dim=-1) / draft.float().norm(dim=-1).clamp_min(1e-12)
        ).reshape_as(targets.valid),
    }


def paired_document_interval(
    documents, *, equivalence_margin, samples=2000, seed=0, comparison=("draft", "final")
):
    """Document-weighted paired bootstrap; documents must be independent units.

    This helper uses a private CPU RNG. Callers must aggregate fragments of a
    document before supplying them and declare the CE margin before viewing data.
    """
    import math

    if not math.isfinite(equivalence_margin) or equivalence_margin <= 0:
        raise ValueError("declare a finite positive practical equivalence margin")
    if type(samples) is not int or samples < 1 or len(documents) < 2:
        raise ValueError("need at least two independent documents and positive samples")
    left, right = comparison
    gains = torch.tensor(
        [
            float((doc["ce_sums"][left] - doc["ce_sums"][right]) / doc["tokens"])
            for doc in documents
        ],
        dtype=torch.float64,
    )
    generator = torch.Generator().manual_seed(seed)
    means = torch.stack(
        [
            gains[torch.randint(len(gains), (len(gains),), generator=generator)].mean()
            for _ in range(samples)
        ]
    )
    low, high = means.quantile(torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return {
        "mean_gain": float(gains.mean()),
        "ci95": (low, high),
        "equivalence_margin": equivalence_margin,
        "within_margin": low > -equivalence_margin and high < equivalence_margin,
        "documents": len(gains),
        "weighting": "equal per document",
        "comparison": comparison,
    }
