"""Select a four-epoch configuration and delegate to the HRM-Text training adapter."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def command(arm, source, output, nproc):
    return [sys.executable, "-m", "torch.distributed.run", "--standalone",
            f"--nproc-per-node={nproc}", "-m", "hrm_text_tf.official.train",
            "--source", str(source), "--config", str(HERE / "configs" / (arm + ".yaml")),
            "--run-dir", str(output), "--wandb-mode", "disabled"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("arm", choices=["hrm", "shared_kv", "foresighter", "hrm2"])
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--nproc", required=True, type=int)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    if args.nproc <= 0:
        ap.error("nproc must be positive")
    argv = command(args.arm, args.source, args.output, args.nproc)
    print(shlex.join(argv), flush=True)
    if args.execute:
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(HERE / "src"), env.get("PYTHONPATH")]))
        subprocess.run(argv, env=env, check=True)
