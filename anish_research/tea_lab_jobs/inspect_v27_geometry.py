
# Compatibility shim for checkpoints referencing pathlib._local.
import pathlib
import sys
import types

if "pathlib._local" not in sys.modules:
    module = types.ModuleType("pathlib._local")
    module.PosixPath = pathlib.PosixPath
    module.WindowsPath = pathlib.WindowsPath
    module.PurePosixPath = pathlib.PurePosixPath
    module.PureWindowsPath = pathlib.PureWindowsPath
    module.Path = pathlib.Path
    module.PurePath = pathlib.PurePath
    sys.modules["pathlib._local"] = module

import sys
import copy
import torch
from pathlib import Path

ROOT = Path("/home/anish.mannem/tea-lab/PIWM")
sys.path.insert(0, str(ROOT / "spatial_ae"))

from evaluate_spatial_ae_v2_1 import load_models
from evaluate_spatial_ae_v2_4 import load_checkpoint
from train_lander_spatial_ae_v2_1 import CKPT, V2_CKPT, OUT as V21_OUT
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT
from train_lander_spatial_ae_v2_4 import OUT as V24_OUT

device = torch.device("cpu")

base, _ = load_models(
    device, CKPT, V2_CKPT,
    V21_OUT / "v2_1_best.pt"
)

for name, path, architecture in [
    ("V2.3", V23_OUT / "v2_3_best.pt", "PoseAEV23"),
    ("V2.4", V24_OUT / "v2_4_best.pt", "PoseAEV24"),
]:
    model = copy.deepcopy(base["V2.1"])
    load_checkpoint(model, path, architecture)
    model.eval()

    print(f"\n=== {name} ===")
    print("Checkpoint:", path)
    print("xy_to_screen.weight:")
    print(model.xy_to_screen.weight.detach().numpy())
    print("xy_to_screen.bias:")
    print(model.xy_to_screen.bias.detach().numpy())
    print("theta_sign:", model.theta_sign.item())
    print("theta_bias:", model.theta_bias.item())

    with torch.no_grad():
        states = torch.tensor([
            [0.0, 0.5],
            [0.3, 0.5],
            [-0.3, 0.5],
            [0.0, 0.8],
        ], dtype=torch.float32)

        xy = torch.tanh(model.xy_to_screen(states))

        # align_corners=False pixel-center convention
        px = (xy[:, 0] + 1) * 128 / 2 - 0.5
        py = (xy[:, 1] + 1) * 96 / 2 - 0.5

        for state, x, y in zip(states, px, py):
            print(
                f"world={state.tolist()} "
                f"screen=({x.item():.2f}, {y.item():.2f})"
            )
