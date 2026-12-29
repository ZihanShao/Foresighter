"""Print the paper training phases. Use --execute with a phase number to start one."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def commands(name, data, output, evaluation=None):
    cfg = json.loads((HERE / "configs" / f"{name}.json").read_text())
    post = name == "foresighter"
    code = HERE / ("src/moe_fusion/native" if post else "controls")
    common = [sys.executable, str(code / "train_d1024.py"), "--run-id", f"moe-{name}",
              "--run-dir", str(output), "--data", "local", "--data-root", str(data),
              "--shape", cfg["shape"], "--arm", cfg["arm"], "--flavor", cfg["flavor"],
              "--batch", str(cfg["global_batch_sequences"]), "--schedule-steps", str(cfg["schedule_steps"]),
              "--seed", str(cfg["seed"]), "--data-seed", str(cfg["seed"]),
              "--save-every", str(cfg["save_every_updates"]), "--save-minutes", str(cfg["rolling_save_minutes"]),
              "--eval-every", str(cfg["evaluation_every_updates"])]
    if evaluation is not None:
        common += ["--eval-root", str(evaluation)]
    if post:
        common += ["--fp-layout", cfg["fp_layout"], "--prev-pseudo-fusion",
                   "--fusion-position", cfg["fusion_position"],
                   "--physical-microbatches", str(cfg["physical_gradient_microbatches"])]
    phases = cfg["training_phases"]
    bounds = [phase["stop_step"] for phase in phases]
    if bounds != sorted(set(bounds)) or bounds[0] < 1 or bounds[-1] != cfg["stop_step"]:
        raise ValueError("Expected increasing stop steps ending at the final checkpoint")
    result = []
    for phase in phases:
        argv = common + ["--stop-step", str(phase["stop_step"]),
                         "--microbatches", str(phase["logical_microbatches"])]
        if post:
            argv += ["--gc-interval", str(phase["gc_interval"])]
            if phase["gradient_capacity_units"] is not None:
                argv += ["--gradient-capacity-units", str(phase["gradient_capacity_units"]),
                         "--gradient-capacity-denominator", str(cfg["gradient_capacity_denominator"])]
        result.append(argv)
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=["base", "shared_kv", "foresighter"])
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--eval-root", type=Path)
    ap.add_argument("--phase", type=int, help="One-based index in the printed schedule")
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    plan = commands(args.arm, args.data, args.output, args.eval_root)
    if args.phase is not None and not 1 <= args.phase <= len(plan):
        ap.error(f"Choose a phase between 1 and {len(plan)}")
    if args.execute and args.phase is None:
        ap.error("Choose --phase to execute a single training stage")
    for i, argv in enumerate(plan, 1):
        if args.phase is not None and i != args.phase:
            continue
        print(f"# Phase {i}", flush=True)
        print(shlex.join(argv), flush=True)
        if args.execute:
            env = os.environ.copy()
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE / "src"), env.get("PYTHONPATH")]))
            subprocess.run(argv, env=env, check=True)
