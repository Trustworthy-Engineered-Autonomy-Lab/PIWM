#!/usr/bin/env python3
"""Encode each run once, probe every half of its latent, dump the raw readouts.

`probe_angle.py` answers one (checkpoint, source) question and prints it.  The
figures need several of those side by side, and the encode -- 30k frames through
a 13.5M-parameter trunk -- is the expensive part, so it is done once per run and
shared across the three sources.

    python probe_sweep.py --runs runs/rotvae runs/ablation_nocontract --out runs/probe_sweep.npz

Dumps, per run: the val readout error for `rot`, `inv` and `both`, the summary
numbers, and `u_rot` + `theta` on val so the latent-structure panel can be drawn
without a second encode.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from probe_angle import build_model, chance, features, fit_probe
from rle.data import VariantDataset, load_cache
from rle.eval import encode_variants
from rle.utils import get_device

SOURCES = ("rot", "inv", "both")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", default=["runs/rotvae", "runs/ablation_nocontract"])
    p.add_argument("--data-dir", type=Path, default=Path("pairs_192x128_v4"))
    p.add_argument("--out", type=Path, default=Path("runs/probe_sweep.npz"))
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=64)
    args = p.parse_args()

    device = get_device("auto")
    caches = {s: load_cache(args.data_dir / f"pairs_{s}.npz", with_centroids=False)
              for s in ("train", "val")}

    dump, summary = {}, {}
    for run in args.runs:
        tag = Path(run).name
        ckpt = torch.load(Path(run) / "model_best.pt", map_location=device, weights_only=False)
        model = build_model(ckpt, device)

        enc = {}
        for split, cache in caches.items():
            ld = DataLoader(VariantDataset(cache), batch_size=args.batch_size,
                            shuffle=False, num_workers=2)
            enc[split] = encode_variants(model, ld, device)
        del model
        torch.cuda.empty_cache()

        ttr, tva = enc["train"]["theta"], enc["val"]["theta"]
        dump[f"{tag}/theta"] = tva
        dump[f"{tag}/u_rot"] = enc["val"]["u_rot"]
        summary.setdefault(tag, {})["chance_deg"] = chance(ttr, tva)["mae_deg"]

        for src in SOURCES:
            r = fit_probe(features(enc["train"], src), ttr,
                          features(enc["val"], src), tva, device, steps=args.steps)
            dump[f"{tag}/{src}/err"] = r["err"]
            dump[f"{tag}/{src}/est"] = r["est"]
            summary[tag][src] = {k: v for k, v in r.items() if k not in ("est", "err")}
            print(f"{tag:22} {src:5} MAE {r['mae_deg']:6.2f} deg  "
                  f"median {r['median_deg']:6.2f}  within5 {r['within_5deg']*100:5.1f}%")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **dump)
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
