#!/usr/bin/env python3
"""Replay the 91.75% purple-checker evaluation from saved HiPerGator inputs.

Pass the run directory checkpoints/ae_legacy_diffusion_55187413, which contains
plan.json and sam_state/arm.json, and a fresh output directory. The saved plan
references the frozen state_control AE, cached two-step test pairs, final
sam_state denoiser, and dynamics checkpoint. The 367/400 theta result was
recorded by recovery job 55190719 with guidance and per-pair selection.
"""

import argparse
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="saved comparison run directory")
    parser.add_argument("--out", type=Path, required=True, help="fresh evaluation output directory")
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"choose a fresh --out directory: {args.out}")

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import compat
    import experiment

    compat.verify_code()
    run = args.run.resolve()
    plan = compat.read(run / "plan.json")
    plan["out"] = str(run)
    experiment.evaluate_one(plan, "sam_state", destination=args.out.resolve())


if __name__ == "__main__":
    main()
