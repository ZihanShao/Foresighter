"""Offline tests for the public entry points and architectural contracts."""
import json
import math
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("evaluation", "scripts", "src")]
from score import score
from resources import architectures, decode_resources


class ReleaseTests(unittest.TestCase):
    def test_resource_budget(self):
        spec = architectures()
        costs = decode_resources(spec)
        def kv(name):
            return spec[name]["banks"] * spec[name]["width"]
        self.assertAlmostEqual(kv("foresighter") / kv("hrm2"), 55 / 112)
        self.assertEqual(kv("hrm"), kv("shared_kv"))
        self.assertEqual(round(costs["foresighter"]["forward_flops"] / 1e9, 2), 20.97)
        self.assertEqual(round(costs["hrm2"]["forward_flops"] / 1e9, 2), 22.00)

    def test_equal_task_weight(self):
        xs = [dict(task="a", loss_sum=1, num_tokens=1), dict(task="a", loss_sum=7, num_tokens=3),
              dict(task="b", loss_sum=1, num_tokens=1)]
        self.assertAlmostEqual(score("moe", xs, 2)["macro_ppl"], math.exp(1.5))
        scores = [dict(task="a", score=1), dict(task="a", score=0), dict(task="b", score=0)]
        self.assertEqual(score("dense", scores, 2)["percent"], 25)
        with self.assertRaises(ValueError):
            score("qwen", scores)

    def test_local_provider_and_targets(self):
        from foresighter.qwen.qwen_sft_execution import OrderedDataset, batch_for
        class Toy:
            entries = [dict(verified_num_tokens=5, verified_num_loss_tokens=4)]
            def __len__(self):
                return 1
            def __getitem__(self, i):
                return dict(input_ids=list(range(5)),
                            supervised_token_spans=[dict(start=1, end=3), dict(start=3, end=5)])
        with patch.dict(sys.modules, toy_provider=SimpleNamespace(open_dataset=lambda *_: Toy())):
            examples = OrderedDataset(None, "train", "toy_provider")
            batch = batch_for(examples, [0], alignment=8, pad_token_id=0)
        self.assertEqual(examples.tokens_through(1), 5)
        self.assertEqual(batch["main_label_count"], 4)
        self.assertEqual(batch["aux_labels"].tolist()[0], [2, -100, 4, -100, -100, -100, -100, -100])

    def test_qwen_configuration(self):
        arms = ["base", "shared_kv", "foresighter"]
        cfg = [json.loads((ROOT / "experiments/qwen/configs" / (arm + ".json")).read_text()) for arm in arms]
        self.assertEqual([c["condition"] for c in cfg], ["BASELINE", "LOOP_KV_REUSE", "FORESIGHT_POST"])
        for key in ("model", "optimizer", "world_size", "seed"):
            self.assertTrue(all(c[key] == cfg[0][key] for c in cfg))
        f = cfg[-1]["foresight"]
        self.assertEqual(f["fusion_position"], "post_refiner")
        self.assertEqual((f["draft_group"], f["draft_topk"], f["future_lambda"]), (32, 128, 0.2))
        self.assertEqual(f["refiner_reuse"], [1, 5, 3])

    def test_native_argument_parsing(self):
        commands = runpy.run_path(str(ROOT / "experiments/moe/train.py"))["commands"]
        for name, arm in [("base", "v"), ("shared_kv", "l-kv"), ("foresighter", "f-p")]:
            plan = commands(name, "inputs", "outputs")
            self.assertEqual(len(plan), 3 if arm == "f-p" else 2)
            for argv in plan:
                self.assertEqual(argv[argv.index("--arm") + 1], arm)
                self.assertEqual(argv[argv.index("--shape") + 1], "d768")
                self.assertEqual(argv[argv.index("--schedule-steps") + 1], "11420")
                self.assertEqual("--prev-pseudo-fusion" in argv, arm == "f-p")
                with patch.object(sys, "path", sys.path.copy()):
                    module = runpy.run_path(argv[1])
                    if arm == "f-p":
                        self.assertEqual(module["FORESIGHT"][arm], (0.2, 1))
                        self.assertEqual(module["FP_LAYOUTS"]["C"][-1], (1, 5, 3))
                        self.assertEqual(argv[argv.index("--fusion-position") + 1], "post_refiner")
                        args = module["build_parser"]().parse_args(argv[2:])
                        self.assertEqual(args.fp_layout, "C")
                    else:
                        args = module["build_parser"]().parse_args(argv[2:])
                        module["validate_args"](args)
            self.assertEqual(argv[argv.index("--stop-step") + 1], "11420")


if __name__ == "__main__":
    unittest.main()
