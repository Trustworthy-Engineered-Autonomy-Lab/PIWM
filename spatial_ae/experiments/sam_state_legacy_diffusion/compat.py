"""Frozen checkpoint compatibility; keep the historical pipeline in world coordinates."""
from pathlib import Path
from contextlib import contextmanager
import hashlib
import json
import sys
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'legacy'))
import spatial_ae_diffusion as base
import spatial_guided_diffusion as guided
from architecture import SpatialLanderAE, SegmentationPoseSpatialAE


def read(path):
    return json.loads(Path(path).read_text())


def verify_code():
    for name, info in read(ROOT / 'PROVENANCE.json')['files'].items():
        if base.file_hash(ROOT / 'legacy' / name) != info['bundled_sha256']:
            raise ValueError('Bundled runtime changed: ' + name)


def state_hash(state):
    value = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        value.update(name.encode())
        value.update(str(tensor.dtype).encode())
        value.update(str(tuple(tensor.shape)).encode())
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def validate_calibration(calibration):
    c = np.asarray(calibration['coefficients'], dtype=float)
    inv = np.asarray(calibration['inverse'], dtype=float)
    if c.shape != (3, 2) or inv.shape != (2, 2) or not np.isfinite(c).all() or not np.isfinite(inv).all():
        raise ValueError('Invalid coordinate adapter.')
    if np.linalg.cond(c[:2]) > 100 or not np.allclose(c[:2] @ inv, np.eye(2), atol=1e-7):
        raise ValueError('Noninvertible/inconsistent coordinate adapter.')
    if calibration.get('fitting_split') != 'train only':
        raise ValueError('Coordinate calibration must have been fit on training frames only.')


class CoordinateAE(nn.Module):
    """Physical pose at the pipeline boundary; native pose inside the decoder."""
    def __init__(self, native, calibration=None):
        super().__init__()
        self.native = native
        self.appearance_channels = native.appearance_channels
        self.image_coordinates = calibration is not None
        if calibration is not None:
            validate_calibration(calibration)
            self.register_buffer('coefficients', torch.tensor(calibration['coefficients'], dtype=torch.float64))
            self.register_buffer('inverse', torch.tensor(calibration['inverse'], dtype=torch.float64))

    def world_pose(self, pose):
        if not self.image_coordinates:
            return pose
        xy = ((pose[..., :2].double() - self.coefficients[2]) @ self.inverse).to(pose.dtype)
        return torch.cat((xy, pose[..., 2:3]), -1)

    def native_pose(self, pose):
        if not self.image_coordinates:
            return pose
        xy = (pose[..., :2].double() @ self.coefficients[:2] + self.coefficients[2]).to(pose.dtype)
        return torch.cat((xy, pose[..., 2:3]), -1)

    def encode_latent(self, image):
        return self.from_native_latent(self.native.encode_latent(image))

    def from_native_latent(self, latent):
        return torch.cat((self.world_pose(latent[:, :3]), latent[:, 3:]), 1)

    def to_native_latent(self, latent):
        return torch.cat((self.native_pose(latent[:, :3]), latent[:, 3:]), 1)

    def decode(self, latent):
        return self.native.decode(self.to_native_latent(latent))


@contextmanager
def check_precision():
    """Disable TF32 only for the diagnostic; restore the production settings."""
    matmul = torch.backends.cuda.matmul.allow_tf32
    convolution = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = convolution


def reconstruction_check(model, native, adapted):
    """Compare one encoder result with its adapted round trip, with explicit units.

    RGB max tolerance is 0.0255 of one uint8 level, and mean tolerance is
    0.000255 of one level. Coordinate errors are checked independently even
    if a decoder ignores its pose input. No repeated encoding is involved.
    """
    with torch.inference_mode():
        production_a, production_b = model.decode(adapted), model.native.decode(native)
        production_delta = (production_a - production_b).abs()
        production_max = float(production_delta.max())
        production_mean = float(production_delta.mean())
    with torch.inference_mode(), check_precision():
        restored = model.to_native_latent(adapted)
        a, b = model.decode(adapted), model.native.decode(native)
        xy_delta = (restored[:, :2] - native[:, :2]).abs()
        rgb_delta = (a - b).abs()
        finite = all(bool(torch.isfinite(v).all()) for v in (native, adapted, restored, a, b))
        same_theta = torch.equal(restored[:, 2], native[:, 2])
        same_grid = torch.equal(restored[:, 3:], native[:, 3:])
        metrics = dict(finite=finite, theta_exact=same_theta, appearance_exact=same_grid,
            native_xy_max_abs=xy_delta.amax(0).tolist(), rgb_max_abs=float(rgb_delta.max()),
            rgb_mean_abs=float(rgb_delta.mean()), native_xy_atol=1e-6,
            production_rgb_max_abs=production_max, production_rgb_mean_abs=production_mean,
            rgb_max_atol=1e-4, rgb_mean_atol=1e-6,
            precision='float64 affine operations; float32 AE; TF32 disabled only for this check',
            single_encoding=True)
        if model.image_coordinates:
            metrics['centroid_max_error_pixels'] = (xy_delta.amax(0) * xy_delta.new_tensor([127/2, 95/2])).tolist()
        metrics['passed'] = bool(finite and bool(torch.isfinite(production_delta).all()) and same_theta and same_grid and
            float(xy_delta.max()) <= metrics['native_xy_atol'] and
            metrics['rgb_max_abs'] <= metrics['rgb_max_atol'] and
            metrics['rgb_mean_abs'] <= metrics['rgb_mean_atol'])
        return metrics


def load_ae(path, device, expected_hash=None, calibration=None):
    checksum = base.file_hash(path)
    if expected_hash is not None and checksum != expected_hash:
        raise ValueError('AE checkpoint differs from its prepared cache.')
    payload = base.load_pt(path)
    architecture = payload.get('architecture')
    if architecture == 'SpatialLanderAE':
        if calibration is not None:
            raise ValueError('State-head AE must retain its native world pose.')
        native = SpatialLanderAE(payload['appearance_channels'])
    elif architecture == 'SegmentationPoseSpatialAE':
        if calibration is None or payload.get('pose_representation') != 'normalized_image_centroid_and_mask_heading':
            raise ValueError('Segmentation-pose AE requires its verified image/world adapter.')
        native = SegmentationPoseSpatialAE(payload['appearance_channels'], payload['pose_power'])
    else:
        raise ValueError('Unsupported spatial AE architecture.')
    native.load_state_dict(payload['model_state_dict'], strict=True)
    model = CoordinateAE(native, calibration).to(device).eval().requires_grad_(False)
    return model, dict(path=str(Path(path).resolve()), sha256=checksum, epoch=int(payload['epoch']),
        architecture=architecture, channels=model.appearance_channels, spatial_shape=[6, 8],
        pipeline_pose='simulator/world x,y,theta',
        adapter='affine image/world x,y conversion; theta and appearance unchanged' if calibration else 'identity')


def panel(path, images, titles):
    """PIL formatting replaces only historical plotting, not numerical operations."""
    from PIL import Image, ImageDraw
    columns = 3
    width, height = 384, 318
    canvas = Image.new('RGB', (columns * width, ((len(images) + columns - 1) // columns) * height), 'white')
    draw = ImageDraw.Draw(canvas)
    for i, (image, title) in enumerate(zip(images, titles)):
        if isinstance(image, torch.Tensor):
            image = image.detach().cpu().permute(1, 2, 0).numpy()
        rgb = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
        x, y = (i % columns) * width, (i // columns) * height
        draw.multiline_text((x + 4, y + 3), str(title), fill='black')
        canvas.paste(Image.fromarray(rgb).resize((384, 288), Image.Resampling.NEAREST), (x, y + 30))
    canvas.save(path)
