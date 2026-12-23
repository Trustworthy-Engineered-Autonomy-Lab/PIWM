#!/usr/bin/env python3
"""Collect the resolution-ladder oracle runs into one table.

Reports head parameter count alongside R^2, because at fixed --depth the
flattened head grows with input resolution: that capacity difference is a
confound working *in favour* of the high-resolution rungs, so it has to be
visible when reading the angle column.
"""
from __future__ import annotations

import json
from pathlib import Path

DIMS = ["x", "y", "vx", "vy", "angle", "angular_vel"]


def head_params(h: int, w: int, depth: int, base: int, hidden: int) -> int:
    out_ch = base * 2 ** (depth - 1)
    flat = out_ch * (h >> depth) * (w >> depth)
    return flat * hidden + hidden + hidden * 8 + 8


def main():
    rows = []
    for run in sorted(Path("runs").glob("oracle_r*")) + [Path("runs/oracle_data")]:
        f = run / "final_metrics.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())
        cfg = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else {}
        meta_dir = Path(cfg.get("data_dir", "data"))
        try:
            meta = json.loads((meta_dir / "frames_meta.json").read_text())
            h, w = meta["splits"]["train"]["image_shape"][:2]
        except Exception:
            meta, h, w = None, 96, 128
        rows.append({
            "name": f"{w}x{h}", "run": run.name, "h": h, "w": w,
            "params": head_params(h, w, cfg.get("depth", 4), cfg.get("base_channels", 32),
                                  cfg.get("hidden", 256)),
            # measured off the cache, not derived from geometry: below ~192 wide,
            # antialiasing dissolves the legs under any colour threshold, so the
            # geometric estimate (61 px native, scaled) reads ~45% high there
            "lander_px": meta.get("lander_px_median", 61.0 / (600.0 / w)) if meta else 61.0 / (600.0 / w),
            "mean_r2": d["best_mean_r2"], "epoch": d["best_epoch"],
            **{k: d["metrics"][k]["r2"] for k in DIMS},
            "contact": d["metrics"]["_summary"]["contact_accuracy"],
        })
    if not rows:
        raise SystemExit("no completed runs found under runs/oracle_r*")
    rows.sort(key=lambda r: r["w"])

    hdr = f"{'render':>9} {'lander':>7} {'head':>8} | " + " ".join(f"{k:>7}" for k in DIMS) + \
          f" | {'contact':>7} {'mean':>6}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        print(f"{r['name']:>9} {r['lander_px']:>6.1f}p {r['params']/1e6:>7.1f}M | " +
              " ".join(f"{r[k]:>7.3f}" for k in DIMS) +
              f" | {r['contact']:>7.3f} {r['mean_r2']:>6.3f}")

    base = next((r for r in rows if r["run"] == "oracle_data"), rows[0])
    print(f"\ndelta vs {base['name']} ({base['run']}):")
    for r in rows:
        if r["run"] == base["run"]:
            continue
        print(f"  {r['name']:>9} " + "  ".join(f"{k} {r[k]-base[k]:+.3f}" for k in DIMS))


if __name__ == "__main__":
    main()
