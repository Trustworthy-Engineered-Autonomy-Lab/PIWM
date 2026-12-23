#!/usr/bin/env python3
"""Compare original and reconstructed Lunar Lander theta estimates on paired validation frames."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

DEFAULT_BASE = Path('/blue/iruchkin/anish.mannem/spatial_comparison')
DEFAULT_DATA = Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--repo', type=Path, default=Path.home() / 'tea-lab/PIWM')
    p.add_argument('--base', type=Path, default=DEFAULT_BASE)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    args = p.parse_args()

    sys.path.insert(0, str(args.repo / 'diffusion'))
    from constraint_checker import extract_theta

    csv_path = args.base / 'baseline_evaluation_epoch20/baseline_per_sample.csv'
    with csv_path.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f'No evaluation rows found in {csv_path}')

    with np.load(args.data, allow_pickle=False) as data:
        frames = data['frame']
        states = data['state']
        original_errors = []
        reconstructed_errors = []
        original_only_available = 0
        reconstructed_only_available = 0
        for row in rows:
            idx = int(row['index'])
            img = frames[idx].astype(np.float32)
            if img.max() > 1:
                img /= 255.0
            original_theta = extract_theta(img)
            reconstructed_error = float(row['theta_error'])
            original_valid = original_theta is not None and np.isfinite(original_theta)
            reconstructed_valid = np.isfinite(reconstructed_error)
            original_only_available += int(original_valid)
            reconstructed_only_available += int(reconstructed_valid)
            if not (original_valid and reconstructed_valid):
                continue
            delta = float(original_theta) - float(states[idx, 2])
            original_errors.append(abs(np.arctan2(np.sin(delta), np.cos(delta))))
            reconstructed_errors.append(reconstructed_error)

    original_errors = np.asarray(original_errors)
    reconstructed_errors = np.asarray(reconstructed_errors)
    n = len(original_errors)
    print(f'Validation rows: {len(rows)}')
    print(f'Original theta detectable: {original_only_available}')
    print(f'Reconstructed theta detectable: {reconstructed_only_available}')
    print(f'Paired frames: {n}')
    if not n:
        raise RuntimeError('No paired frames with detectable theta.')
    print(f'Original paired pass rate: {100 * np.mean(original_errors <= 0.30):.2f}%')
    print(f'Reconstructed paired pass rate: {100 * np.mean(reconstructed_errors <= 0.30):.2f}%')
    print(f'Original paired mean error: {np.mean(original_errors):.6f} rad')
    print(f'Reconstructed paired mean error: {np.mean(reconstructed_errors):.6f} rad')
    print('DIAGNOSTIC COMPLETED')


if __name__ == '__main__':
    main()

