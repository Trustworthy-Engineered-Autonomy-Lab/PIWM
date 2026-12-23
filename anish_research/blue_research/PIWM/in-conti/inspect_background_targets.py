import glob
import os
import numpy as np


DATA_ROOT = (
    "/blue/iruchkin/a.toshniwal/"
    "tea_lab/tea_lab/PIWM/dynamic/data/"
    "lunar/lunar_discrete/train"
)

files = sorted(
    glob.glob(
        os.path.join(DATA_ROOT, "shard_*", "*.npz")
    )
)[:1000]

targets = []

for path in files:
    d = np.load(path)

    # 11 terrain heights
    terrain_y = d["terrain_y"].astype(np.float32)

    # helipad geometry
    helipad = np.array([
        float(d["helipad_x1"]),
        float(d["helipad_x2"]),
        float(d["helipad_y"]),
    ], dtype=np.float32)

    target = np.concatenate([
        terrain_y,
        helipad
    ])

    targets.append(target)

targets = np.stack(targets)

print("Files:", len(files))
print("Target shape:", targets.shape)

print("\nPer-dimension mean:")
print(targets.mean(axis=0))

print("\nPer-dimension std:")
print(targets.std(axis=0))

print("\nMinimum:")
print(targets.min(axis=0))

print("\nMaximum:")
print(targets.max(axis=0))

