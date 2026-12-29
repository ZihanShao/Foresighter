"""CPU tests using random weights. No data, checkpoint, or accelerator is required."""
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("src", "experiments/qwen", "experiments/dense/src")]
from smoke import tiny, features, CachedQwenSFT
from foresighter.qwen.sft_batches import auxiliary_targets
from foresighter.interventions import post, perturb, candidate
from hrm_text_tf.official.config import load_overrides, split_experiment
from hrm_text_tf.official.lookahead import LookaheadLM, model_settings


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.ids = torch.tensor([[1, 25, 421, 115, 60, 53, 39, 507]])

    @torch.no_grad()
    def test_causality_and_cache(self):
        for arm in ("base", "shared_kv", "foresighter"):
            with self.subTest(arm=arm):
                model = tiny(arm).eval()
                if arm == "foresighter":
                    # A zero-initialized residual would make a broken shift invisible.
                    model.previous_fusion.output.weight.normal_(std=0.01)
                hidden, u, _ = features(model, self.ids)
                modified = self.ids.clone()
                modified[:, 5:] += 13
                other, future, _ = features(model, modified)
                torch.testing.assert_close(hidden[:, :5], other[:, :5])
                if u is not None:
                    torch.testing.assert_close(u[:, :5], future[:, :5])
                cache = CachedQwenSFT(model, max_context=32)
                for length in range(5, 9):
                    ids = self.ids[:, :length]
                    logits = cache.prefill(ids) if length == 5 else cache.append(ids[:, -1:])
                    expected = model.backbone.lm_head(hidden[:, length-1])
                    torch.testing.assert_close(logits, expected, atol=2e-5, rtol=2e-4)
                    self.assertEqual(cache.length, length)
                    self.assertEqual(len(cache.real), len(model.backbone.model.layers))
                    for bank in cache.real:
                        if "k" in bank:
                            self.assertEqual(bank["k"].shape[-2], length)

    def test_auxiliary_targets(self):
        inp = self.ids
        spans = torch.tensor([[-1, 0, 0, 1, 1, 1, 1, 1]])
        docs = torch.tensor([[0, 0, 0, 0, 0, 1, 1, 1]])
        valid = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 0]], dtype=torch.bool)
        y = auxiliary_targets(inp, inp, spans, docs, valid)
        self.assertEqual(y.tolist()[0], [421, -100, 60, -100, -100, -100, -100, -100])

    def test_gradient_from_both_losses(self):
        model = tiny().train()
        valid = torch.ones_like(self.ids, dtype=torch.bool)
        doc = torch.zeros_like(self.ids)
        aux = auxiliary_targets(self.ids, self.ids, doc, doc, valid)
        outputs = model(self.ids, self.ids, valid, doc, aux_labels=aux, aux_label_count=6)
        self.assertEqual(outputs["main_label_count"], 7)
        for key in ("main_loss_sum", "aux_loss_sum"):
            grad, = torch.autograd.grad(outputs[key], model.a2_embed.weight, retain_graph=True)
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0)

    @torch.no_grad()
    def test_residual_boundary_and_intervention(self):
        model = tiny().eval()
        mod = model.previous_fusion
        mod.output.weight.normal_(std=0.03)
        emb = model.backbone.model.embed_tokens(self.ids)
        r, u = torch.randn_like(emb), torch.randn_like(emb)
        valid = torch.ones_like(self.ids, dtype=torch.bool)
        doc = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1]])
        args = (r, u, emb, valid, doc)
        result = mod(*args)
        torch.testing.assert_close(result[:, [0, 3]], r[:, [0, 3]])
        edited = post(mod, args, torch.tensor([2]), torch.zeros(1, emb.shape[-1]))
        self.assertEqual((edited != result).any(-1).nonzero().tolist(), [[0, 2]])
        torch.testing.assert_close(result, mod(*args))

    @torch.no_grad()
    def test_draft_and_identity_replacement(self):
        m = tiny().eval()
        x = torch.randn(3, 32)
        e, ids = m.draft(x)
        self.assertEqual(tuple(ids.shape), (3, 128))
        for row in ids:
            self.assertEqual(len((row // 32).unique()), 128)
        y, _ = perturb(m, x, e, torch.full((3,), 0.2), ids[:, 0], ids[:, 0])
        torch.testing.assert_close(y, e)

    @torch.no_grad()
    def test_reordered_cached_decoding(self):
        from foresighter.qwen.qwen_sft_batched_generation import SelectableQwenCache
        ids = torch.randint(1, 252, (3, 8), generator=torch.Generator().manual_seed(384))
        for arm in ("base", "shared_kv", "foresighter"):
            model = tiny(arm).eval()
            if arm == "foresighter":
                model.previous_fusion.output.weight.normal_(std=0.025)
            cache = SelectableQwenCache(model, max_context=32)
            cache.prefill(ids[:, :7])
            got = cache.subset([2, 0]).append(ids[[2, 0], 7:8])
            expected = CachedQwenSFT(model, max_context=32).prefill(ids[[2, 0]])
            torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-4)

    def test_dense_prefix_and_draft(self):
        from dataclasses import replace
        from hrm_text_tf.hf.lookahead import MatchedLookahead
        _, spec = split_experiment(load_overrides(ROOT / "experiments/dense/configs/foresighter.yaml"))
        cfg = model_settings(spec.lookahead, vocab_size=256, losses=spec.losses)
        cfg.model = replace(cfg.model, hidden_size=64, intermediate_size=128, num_attention_heads=4,
                            num_key_value_heads=4, l_layers=2, h_layers=2, num_hidden_layers=4)
        cfg.lookahead = replace(cfg.lookahead, attention_backend="sdpa")
        torch.manual_seed(384)
        model = MatchedLookahead(cfg).eval()
        x = torch.randint(1, 200, (1, 8))
        changed = x.clone()
        changed[:, 5:] += 4
        with torch.no_grad():
            original = model(x).logits
            perturbed = model(changed).logits
            torch.testing.assert_close(original[:, :5], perturbed[:, :5])
        logits = torch.randn(1, 3, 256, requires_grad=True)
        indices, weights = model._pseudo_candidates(None, draft_logits=logits)
        scores, expected = logits.topk(128, dim=-1)
        torch.testing.assert_close(indices, expected)
        torch.testing.assert_close(weights, scores.softmax(-1))
        weights[:, :, 0].sum().backward()
        self.assertGreater(logits.grad.abs().sum().item(), 0)

    def test_dense_paper_config(self):
        root = ROOT / "experiments/dense/configs"
        for name in ("hrm", "hrm2", "shared_kv", "foresighter"):
            _, spec = split_experiment(load_overrides(root / (name + ".yaml")))
            if name == "foresighter":
                self.assertEqual(spec.lookahead.parameter_count(), 1209371040)
                self.assertEqual(spec.lookahead.refiner_repeats, 2)
                self.assertEqual(spec.lookahead.h_cycles, 2)
                self.assertEqual(spec.lookahead.pseudo_top_k, 128)
                self.assertEqual(spec.lookahead.pseudo_candidate_mode, "soft_embedding")
                self.assertEqual(spec.losses.future_loss_weight, 0.2)
                self.assertEqual(spec.losses.draft_loss_weight, 0.0)
                with torch.device("meta"):
                    model = LookaheadLM(model_settings(spec.lookahead, losses=spec.losses))
                self.assertEqual(sum(p.numel() for p in model.parameters()), 1209371040)


if __name__ == "__main__":
    unittest.main()
