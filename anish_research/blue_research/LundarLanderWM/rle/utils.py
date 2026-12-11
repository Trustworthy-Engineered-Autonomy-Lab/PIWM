"""Small shared helpers: seeding, devices, checkpoints, CSV logging."""

from __future__ import annotations

import csv
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(arg: str = "auto") -> torch.device:
    if arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(arg)


def count_params(module: torch.nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def _jsonable(o):
    """Fallback encoder: arrays and tensors become lists, everything else a float."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if hasattr(o, "detach"):
        return o.detach().cpu().numpy().tolist()
    return float(o)


def save_json(path: str | Path, obj) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_jsonable)


class CSVLogger:
    """Append-only CSV log that widens when a row brings new keys.

    Diagnostics that only run every N epochs would otherwise be dropped
    silently: the first row fixes the header, and it is written on an epoch that
    has not run them yet.  When a wider row arrives the file is rewritten with
    the union of the columns -- it is a few hundred lines, so this is cheaper
    than the class of bug it removes.
    """

    def __init__(self, path: str | Path, append: bool = False):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fields: list[str] = []
        self._rows: list[dict] = []
        if self.path.exists():
            if append:
                with open(self.path, newline="") as f:
                    reader = csv.DictReader(f)
                    self._fields = list(reader.fieldnames or [])
                    self._rows = list(reader)
            else:
                self.path.unlink()

    def log(self, row: dict) -> None:
        new = [k for k in row if k not in self._fields]
        self._rows.append({k: row.get(k, "") for k in row})
        if new:
            self._fields += new
            self._rewrite()
        else:
            with open(self.path, "a", newline="") as f:
                csv.DictWriter(f, self._fields).writerow(
                    {k: row.get(k, "") for k in self._fields})

    def _rewrite(self) -> None:
        with open(self.path, "w", newline="") as f:
            w = csv.DictWriter(f, self._fields)
            w.writeheader()
            for r in self._rows:
                w.writerow({k: r.get(k, "") for k in self._fields})


class Timer:
    def __init__(self):
        self.t0 = time.time()

    def elapsed(self) -> float:
        return time.time() - self.t0

    def fmt(self) -> str:
        s = int(self.elapsed())
        return f"{s // 3600:d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def cosine_warmup_lambda(total_steps: int, warmup_steps: int, min_ratio: float = 0.02):
    """LR multiplier: linear warmup then cosine decay to `min_ratio` of base LR."""

    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, progress)
        cos = 0.5 * (1.0 + np.cos(np.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cos

    return fn


def save_checkpoint(path: str | Path, model: torch.nn.Module, config: dict, extra: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model": model.state_dict(), "config": config}
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def env_summary(device: torch.device) -> str:
    parts = [f"torch {torch.__version__}", f"device {device}"]
    if device.type == "cuda":
        parts.append(torch.cuda.get_device_name(device))
        free, total = torch.cuda.mem_get_info(device)
        parts.append(f"{free / 2**30:.1f}/{total / 2**30:.1f} GiB free")
    parts.append(f"cpus {os.cpu_count()}")
    return " | ".join(parts)
