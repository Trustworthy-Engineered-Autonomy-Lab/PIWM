"""Exact historical RGB mask functions plus original-AE checkpoint loader."""
import numpy as np
import torch
import torch.nn.functional as F
from architecture import SpatialLanderAE

def hard_mask(image):
    """HWC [0,1]; same quantization and rules as the supplied hard checker."""
    rgb = (np.clip(image, 0, 1) * 255).astype(np.uint8).astype(np.int16)
    r, g, b = rgb.transpose(2, 0, 1)
    return (b > 100) & (b > g + 20) & (r > 50) & (r < 220)

def soft_mask_log(image, temperature=0.02):
    r, g, b = image.unbind(1)
    # Work in log space to keep useful gradients when purple is initially faint.
    return (F.logsigmoid((b - 100 / 255) / temperature)
            + F.logsigmoid((b - g - 20 / 255) / temperature)
            + F.logsigmoid((r - 50 / 255) / temperature)
            + F.logsigmoid((220 / 255 - r) / temperature))

def load_spatial(path, device):
    payload=torch.load(path,map_location="cpu",weights_only=False,mmap=False)
    if payload.get("architecture")!="SpatialLanderAE":raise ValueError("Use the comparison adapter for segmentation-pose AEs.")
    model=SpatialLanderAE(payload["appearance_channels"])
    model.load_state_dict(payload["model_state_dict"],strict=True)
    return model.to(device),payload["epoch"]
