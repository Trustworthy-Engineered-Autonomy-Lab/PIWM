"""Pinned data, metrics and architecture adapters from the preceding experiment.
No segmentation model is defined or loaded in this module.
"""
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, str(Path(__file__).resolve().parent / 'dependencies'))


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def csv_write(path, rows):
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rgb_array(frame):
    if frame.dtype == np.uint8:
        return frame.astype(np.float32) / 255
    value = frame.astype(np.float32)
    if not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError('RGB frames must be uint8 or finite float in [0,1].')
    return value


def load_archive(path, state_cols=(0, 1, 2)):
    with np.load(path, allow_pickle=False) as archive:
        images, raw = archive['frame'], archive['state']
    if images.ndim != 4 or images.shape[1:] != (96, 128, 3):
        raise ValueError(f'Expected N,96,128,3 frames; got {images.shape}')
    if images.dtype != np.uint8 and not np.issubdtype(images.dtype, np.floating):
        raise ValueError('Unsupported RGB dtype.')
    if len(set(state_cols)) != 3 or min(state_cols) < 0 or raw.ndim != 2 or len(raw) != len(images) or max(state_cols) >= raw.shape[1]:
        raise ValueError('State columns must identify x,y,theta explicitly.')
    states = raw[:, list(state_cols)].astype(np.float32)
    if not np.isfinite(states).all():
        raise ValueError('Physical state labels must be finite.')
    return images, states


def load_split(path, count):
    with np.load(path, allow_pickle=False) as saved:
        train, val = saved['train'], saved['validation']
    if any(a.ndim != 1 or not len(a) or not np.issubdtype(a.dtype, np.integer) for a in (train, val)):
        raise ValueError('Train/validation arrays must be nonempty 1D integer arrays.')
    if not np.array_equal(np.sort(np.concatenate([train, val])), np.arange(count)):
        raise ValueError('Train and validation indices must partition the archive exactly.')
    return train, val


def save_panel(path, source, prediction=None, target_mask=None, predicted_mask=None, title=''):
    panels = [('Source', source)]
    if prediction is not None:
        panels.append(('AE reconstruction', prediction))
    for label, mask in [('SAM target', target_mask), ('Student mask', predicted_mask)]:
        if mask is not None:
            panels.append((label, np.repeat(np.asarray(mask)[..., None], 3, axis=2)))
    result = Image.new('RGB', (384 * len(panels), 330), 'white')
    draw = ImageDraw.Draw(result)
    draw.text((5, 3), title[:160], fill='black')
    for j, (label, pixels) in enumerate(panels):
        draw.text((j * 384 + 5, 23), label, fill='black')
        image = Image.fromarray(np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8))
        result.paste(image.resize((384, 288), Image.Resampling.NEAREST), (j * 384, 42))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    result.save(path)


def runtime():
    global torch, nn, F, base
    import torch
    from torch import nn
    import torch.nn.functional as F
    import train_lander_spatial_ae as base


def load_cache(args):
    root = Path(args.cache)
    complete = json.loads((root / 'complete.json').read_text())
    settings = json.loads((root / 'settings.json').read_text())
    if complete['settings_sha256'] != sha(root / 'settings.json'):
        raise ValueError('Cache settings changed after completion.')
    if settings['data_sha256'] != sha(args.data) or settings['split_sha256'] != sha(args.split):
        raise ValueError('Dataset or split differs from the completed SAM cache.')
    images, states = load_archive(args.data)
    train, val = load_split(args.split, len(images))
    arrays = {key: np.load(root / f'{key}.npy', mmap_mode='r', allow_pickle=False)
              for key in ('masks', 'found', 'processed', 'score')}
    if arrays['masks'].shape != (len(images), 96, 128) or not arrays['processed'].all():
        raise ValueError('SAM cache is incomplete or has an invalid shape.')
    for name in ('found', 'processed', 'score'):
        if arrays[name].shape != (len(images),):
            raise ValueError(f'Invalid cache shape: {name}')
    if arrays['masks'].dtype != np.bool_ or arrays['found'].dtype != np.bool_:
        raise ValueError('Cache masks and found flags must be boolean.')
    return images, states, train, val, arrays, settings


class FrameData:
    def __init__(self, images, states, masks, found, provider='sam', augment=False):
        self.images, self.states, self.masks, self.found = images, states, masks, found
        self.provider, self.augment = provider, augment
    def __len__(self):
        return len(self.images)
    def __getitem__(self, index):
        image = torch.from_numpy(rgb_array(self.images[index])).permute(2, 0, 1)
        if self.provider == 'purple':
            mask = base.hard_mask(image.permute(1, 2, 0).numpy())
            found = bool(mask.any())
        else:
            mask = np.asarray(self.masks[index]).copy()
            found = bool(self.found[index])
        meta = base.mask_metadata(mask, crop_size=32, threshold=.65, min_pixels=20)
        mask = torch.from_numpy(mask.astype(np.float32))
        if self.augment:
            if random.random() < .5:
                image, mask = image.flip(-1), mask.flip(-1)
            if random.random() < .25:
                image = image[torch.randperm(3)]
            image = (image * torch.empty(3, 1, 1).uniform_(.7, 1.3)
                     + torch.empty(1).uniform_(-.04, .04)).clamp(0, 1)
            if random.random() < .3:
                image = F.avg_pool2d(image[None], 3, 1, 1)[0]
            image = (image + .015 * torch.randn_like(image)).clamp(0, 1)
        return dict(image=image, mask=mask, state=torch.from_numpy(self.states[index]),
                    found=found, valid=found and meta['valid'], near=meta['near'],
                    x0=meta['x0'], y0=meta['y0'], index=index)


def loader(dataset, ids, args, shuffle=False):
    from torch.utils.data import DataLoader, Subset
    return DataLoader(Subset(dataset, ids.tolist()), batch_size=args.batch_size,
                      shuffle=shuffle, num_workers=args.workers,
                      generator=torch.Generator().manual_seed(args.seed),
                      worker_init_fn=base.seed_worker, pin_memory=torch.cuda.is_available())


def chroma(prediction, target):
    def contrast(image):
        r, g, b = image.unbind(1)
        return torch.stack((r - g, r - b, g - b), 1)
    error = (contrast(prediction) - contrast(target.detach())).abs().mean(1).flatten(1)
    k = max(1, math.ceil(error.shape[1] * .01))
    return error.mean(1) + error.topk(k, dim=1).values.mean(1) + 10 * (error - .02).clamp_min(0).mean(1)


def evaluate_ae(model, dataset, ids, data_loader, device, source_meta):
    from constraint_checker import extract_theta
    model.eval()
    rows = []
    with torch.no_grad():
        for cpu in data_loader:
            image = cpu['image'].to(device)
            pred, latent = model(image)
            bce = F.binary_cross_entropy(pred, image, reduction='none').mean((1, 2, 3)).cpu().numpy()
            xy_error = (latent[:, :2] - cpu['state'][:, :2].to(device)).abs().cpu().numpy()
            for j, idx in enumerate(cpu['index'].tolist()):
                rgb = pred[j].permute(1, 2, 0).cpu().numpy()
                truth = rgb_array(dataset.images[idx])
                tm, pm = base.hard_mask(truth), base.hard_mask(rgb)
                union = int((tm | pm).sum())
                error = base.angle_error(extract_theta(rgb), float(dataset.states[idx, 2]))
                pixel_error = [None, None]
                if tm.any() and pm.any():
                    ty, tx = np.where(tm); py, px = np.where(pm)
                    pixel_error = [abs(float(tx.mean() - px.mean())), abs(float(ty.mean() - py.mean()))]
                meta = source_meta[idx]
                rows.append(dict(index=idx, valid=meta['valid'], near=meta['near'],
                    source_detectable=meta['source_detectable'], theta_error=float(error) if np.isfinite(error) else None,
                    iou=float((tm & pm).sum() / union) if union else 1.,
                    rgb_bce=float(bce[j]), latent_x_mae=float(xy_error[j, 0]), latent_y_mae=float(xy_error[j, 1]),
                    centroid_x_error_pixels=pixel_error[0], centroid_y_error_pixels=pixel_error[1]))
    groups = {}
    for name, chosen in [('all_labeled', rows),
        ('source_detectable', [r for r in rows if r['source_detectable']]),
        ('eligible', [r for r in rows if r['valid']]),
        ('eligible_near', [r for r in rows if r['valid'] and r['near']]),
        ('eligible_far', [r for r in rows if r['valid'] and not r['near']])]:
        def average(key):
            values = [r[key] for r in chosen if r[key] is not None]
            return float(np.mean(values)) if values else None
        passed = sum(r['theta_error'] is not None and r['theta_error'] <= .30 for r in chosen)
        groups[name] = dict(frames=len(chosen), theta_pass=passed,
            theta_rate=passed / len(chosen) if chosen else None,
            missing_theta=sum(r['theta_error'] is None for r in chosen),
            mean_iou=average('iou'), rgb_bce=average('rgb_bce'),
            latent_x_mae=average('latent_x_mae'), latent_y_mae=average('latent_y_mae'),
            centroid_x_mae_pixels=average('centroid_x_error_pixels'), centroid_y_mae_pixels=average('centroid_y_error_pixels'),
            centroid_available_frames=sum(r['centroid_x_error_pixels'] is not None for r in chosen))
    if not groups['eligible']['frames']:
        raise ValueError('No eligible source validation frames.')
    return groups, rows


def model_hash(model):
    result = hashlib.sha256()
    for key, value in model.state_dict().items():
        result.update(key.encode()); result.update(value.detach().cpu().numpy().tobytes())
    return result.hexdigest()
