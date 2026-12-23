#!/usr/bin/env python3
"""Original non-SAM diffusion across three frozen AEs; SAM scoring is post-hoc only."""
import argparse
import contextlib
import gc
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
import numpy as np
import torch
from PIL import Image
import compat
from compat import base, guided

ARMS = ('original', 'sam_state', 'sam_seg_pose')
OUTPUTS = ('initial', 'off_last', 'on_first', 'on_last', 'off_selected', 'on_selected',
           'real_future', 'future_ae', 'pose_swap')
TRAIN_KEYS = ('epochs', 'batch_size', 'lr', 'width', 'blocks', 'diffusion_steps',
              'shape_weight', 'rgb_weight', 'aux_max_t', 'ema_decay', 'seed')
EVAL_KEYS = ('initialization', 'pose_mode', 'split', 'max_pairs', 'sample_steps', 'iterations',
             'start_t', 'refine_steps', 'guidance_step', 'max_update_rms', 'backtracks',
             'theta_weight', 'shape_weight', 'temperature', 'clip_x0', 'seed')
ROOT = Path(__file__).resolve().parent


def announce(message):
    print('[stage] ' + message, flush=True)


def protected_files(paths):
    result = []
    for path in paths:
        path = Path(path).resolve()
        announce('Verifying input: ' + str(path))
        result.append(dict(path=str(path), sha256=base.file_hash(path)))
    return result


def unchanged(plan):
    compat.verify_code()
    for entry in plan['protected_files']:
        if base.file_hash(entry['path']) != entry['sha256']:
            raise ValueError('Protected input changed: ' + entry['path'])


def setup(a):
    compat.verify_code()
    out = Path(a.out).resolve()
    sources = [Path(p).resolve() for p in (a.old_cache, a.old_evaluation, a.seg_cache, ROOT)]
    if out.exists() or any(out == p or p in out.parents or out in p.parents for p in sources):
        raise ValueError('Use a fresh, separate output directory.')
    out.mkdir(parents=True)
    announce('Reading historical settings; no foundation SAM is loaded.')
    old_cache = Path(a.old_cache).resolve()
    manifest = base.cache_manifest(old_cache)
    old_model = base.load_pt(a.old_denoiser)
    if old_model.get('format') != base.FORMAT:
        raise ValueError('Expected the historical denoiser checkpoint format.')
    old_evaluation = compat.read(Path(a.old_evaluation) / 'config.json')
    if old_model['cache_sha256'] != base.file_hash(old_cache / 'manifest.json'):
        raise ValueError('Historical denoiser/cache mismatch.')
    if old_model['ae_sha256'] != manifest['ae']['sha256']:
        raise ValueError('Historical AE/cache mismatch.')
    if old_evaluation['ae']['sha256'] != old_model['ae_sha256'] or old_evaluation['denoiser_sha256'] != base.file_hash(a.old_denoiser):
        raise ValueError('Historical evaluation/checkpoint mismatch.')
    paths = {arm: str(Path(path).resolve()) for arm, path in zip(ARMS, (a.original_ae, a.state_ae, a.seg_ae))}
    if base.file_hash(paths['original']) != old_model['ae_sha256']:
        raise ValueError('Wrong original purple-mask AE.')
    segmentation_cache = Path(a.seg_cache).resolve()
    seg_manifest = compat.read(segmentation_cache / 'manifest.json')
    if seg_manifest['ae']['sha256'] != base.file_hash(paths['sam_seg_pose']):
        raise ValueError('Coordinate calibration belongs to a different segmentation AE.')
    calibration_path = segmentation_cache / 'calibration.json'
    calibration = compat.read(calibration_path)
    compat.validate_calibration(calibration)
    if base.file_hash(calibration_path) != seg_manifest['calibration_sha256']:
        raise ValueError('Coordinate calibration changed.')
    validation_path = segmentation_cache / 'calibration_validation.json'
    validation = compat.read(validation_path)
    if not validation['frames'] or max(validation['median_error_pixels']) > validation['threshold_median_pixels']:
        raise ValueError('Saved coordinate calibration did not pass validation.')
    for split in ('train', 'val', 'test'):
        old_archives = {f['sha256'] for f in manifest['splits'][split]['archives']}
        new_archives = {f['sha256'] for f in seg_manifest['splits'][split]['archives']}
        if old_archives != new_archives:
            raise ValueError('Calibration source trajectory split differs: ' + split)
    all_archives = [{f['sha256'] for f in manifest['splits'][s]['archives']} for s in ('train', 'val', 'test')]
    if any(all_archives[i] & all_archives[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('Train/validation/test archive overlap.')
    dynamics = Path(old_evaluation['settings']['dynamics_checkpoint']).resolve()
    if base.file_hash(dynamics) != old_evaluation['dynamics_sha256']:
        raise ValueError('Historical dynamics checkpoint changed.')
    train = {key: old_model['settings'][key] for key in TRAIN_KEYS}
    evaluation = {key: old_evaluation['settings'][key] for key in EVAL_KEYS}
    if old_model['settings'].get('resume') or evaluation['initialization'] != 'diffusion' or evaluation['pose_mode'] != 'dynamics' or evaluation['split'] != 'test':
        raise ValueError('Expected from-scratch training and source-conditioned dynamics evaluation.')
    if manifest['horizon'] != 2 or manifest['pose_columns'] != [0, 1, 4]:
        raise ValueError('Expected the original two-step dynamics pairing.')
    if train['shape_weight'] <= 0 or train['rgb_weight'] <= 0:
        raise ValueError('Expected original purple shape and RGB auxiliaries.')
    files = list(paths.values()) + [a.old_denoiser, old_cache / 'manifest.json', calibration_path,
        validation_path, segmentation_cache / 'manifest.json', dynamics,
        Path(a.old_evaluation) / 'config.json', Path(a.old_evaluation) / 'measurements.json']
    files += [old_cache / (split + '.pt') for split in ('train', 'val', 'test')]
    protection = protected_files(files)
    base.verify_cache_files(old_cache, manifest, ('train', 'val', 'test'))
    info = {}
    for arm in ARMS:
        model, info[arm] = compat.load_ae(paths[arm], base.device(), calibration=calibration if arm == 'sam_seg_pose' else None)
        if (arm == 'sam_seg_pose') != (info[arm]['architecture'] == 'SegmentationPoseSpatialAE'):
            raise ValueError('Wrong AE architecture for arm: ' + arm)
        del model
    if len({v['channels'] for v in info.values()}) != 1:
        raise ValueError('Denoiser dimensions must match for shared initialization.')
    plan = dict(out=str(out), paths=paths, ae_info=info, old_cache=str(old_cache),
        old_denoiser=str(Path(a.old_denoiser).resolve()), old_evaluation=str(Path(a.old_evaluation).resolve()),
        calibration=calibration, calibration_sha256=base.file_hash(calibration_path),
        calibration_validation=validation, dynamics=str(dynamics),
        project=str(Path(old_evaluation['settings']['project']).resolve()), train_settings=train,
        evaluation_settings=evaluation, save_n=a.save_n, encode_batch=a.encode_batch,
        sam=seg_manifest['sam'], protected_files=protection,
        arms=list(ARMS), provenance=compat.read(ROOT / 'PROVENANCE.json'),
        scope='Historical non-SAM training, purple source-shape guidance and purple requested-pose selection. Foundation SAM is absent during generation; optional scoring is a separate later command.',
        comparison='Frozen AEs; identical pair identities, physical context and true poses, denoiser initialization, training schedule, sampler and selector. AE latent statistics remain separately normalized.',
        checkpoint_policy='Final training epoch for primary comparison; own validation-best saved as secondary.',
        interpretation='original->sam_state changes the AE training setup; sam_state->sam_seg_pose changes pose architecture and supervision. Neither is a loss-only ablation of the original network.',
        heldout_note='These reused 400 pairs are development diagnostics; reused AEs may have seen correlated frames. One training seed does not establish general superiority.')
    base.write_json(out / 'plan.json', plan)
    announce('Inputs verified. Three AEs frozen; preparing identical historical pairs.')
    return plan


def loader(plan, arm):
    def load(path, device, expected_hash=None):
        if Path(path).resolve() != Path(plan['paths'][arm]):
            raise ValueError('Unexpected AE path for this arm.')
        return compat.load_ae(path, device, expected_hash, plan['calibration'] if arm == 'sam_seg_pose' else None)
    return load


def prepare_arm(plan, arm):
    out = Path(plan['out']) / arm
    out.mkdir()
    if arm == 'original':
        base.write_json(out / 'cache_reference.json', dict(path=plan['old_cache'], note='Historical cache reused read-only.'))
        return plan['old_cache']
    cache = out / 'data'
    cache.mkdir()
    source_manifest = base.cache_manifest(plan['old_cache'])
    model, info = loader(plan, arm)(plan['paths'][arm], base.device())
    manifest = dict(source_manifest, ae=info, splits={},
        master_cache_sha256=base.file_hash(Path(plan['old_cache']) / 'manifest.json'),
        pipeline_pose='simulator/world x,y,theta',
        coordinate_adapter=plan['calibration'] if arm == 'sam_seg_pose' else None,
        coordinate_adapter_sha256=plan['calibration_sha256'] if arm == 'sam_seg_pose' else None,
        preparation='Re-encode exactly the historical selected RGB frames; no foundation SAM or mask targets used.')
    for split in ('train', 'val', 'test'):
        announce(f'Encoding {arm} / {split}')
        template = base.load_pt(Path(plan['old_cache']) / (split + '.pt'))
        ids = template['identity'].tolist()
        wanted = {}
        for archive, episode, frame in ids:
            wanted.setdefault((archive, episode), set()).update((frame, frame + template['horizon']))
        lookup = {}
        for archive, item in enumerate(template['files']):
            path = Path(item['path'])
            if base.file_hash(path) != item['sha256']:
                raise ValueError('Trajectory changed: ' + str(path))
            episodes = base.load_episodes(path)
            for episode, (frames, states, actions, done) in enumerate(episodes):
                frames_wanted = sorted(wanted.get((archive, episode), ()))
                for start in range(0, len(frames_wanted), plan['encode_batch']):
                    selected = frames_wanted[start:start + plan['encode_batch']]
                    image = torch.from_numpy(frames[selected].copy()).permute(0, 3, 1, 2).float().to(base.device()) / 255.
                    with torch.inference_mode():
                        native = model.native.encode_latent(image)
                        latent = model.from_native_latent(native)
                        if not lookup:
                            metrics = compat.reconstruction_check(model, native, latent)
                            check_path = cache / (split + '_adapter_check.json')
                            base.write_json(check_path, metrics)
                            announce(f'{arm} / {split} adapter check: ' + json.dumps(metrics))
                            if not metrics['passed']:
                                raise ValueError('Coordinate adapter check failed; measured errors: ' + str(check_path))
                    if not torch.isfinite(latent).all():
                        raise ValueError('Nonfinite encoded latent.')
                    latent = latent.cpu()
                    for j, frame in enumerate(selected):
                        lookup[(archive, episode, frame)] = latent[j].clone()
                # Check the same actual RGB/context/action/physical truth, not just IDs.
                for row, (a, e, frame) in enumerate(ids):
                    if a != archive or e != episode:
                        continue
                    future = frame + template['horizon']
                    physical = base.physical_pose(states[future:future + 1], template['pose_columns'], template['xy_scales'], template['xy_offsets'])[0]
                    if not torch.equal(template['future_rgb'][row], torch.from_numpy(frames[future].copy())):
                        raise ValueError('Future RGB differs from master cache.')
                    if not torch.equal(template['context_raw'][row], torch.from_numpy(states[frame:future].copy())):
                        raise ValueError('Context differs from master cache.')
                    if not torch.equal(template['actions'][row], torch.from_numpy(actions[frame:future].copy())):
                        raise ValueError('Actions differ from master cache.')
                    if not np.allclose(template['future_pose'][row].numpy(), physical, atol=1e-6):
                        raise ValueError('Physical future pose differs from master cache.')
            announce(f'{arm} / {split}: archive {archive + 1}/{len(template["files"])}')
        source = torch.stack([lookup[(a, e, f)] for a, e, f in ids])
        future = torch.stack([lookup[(a, e, f + template['horizon'])] for a, e, f in ids])
        data = dict(template, source=source[:, 3:].reshape(-1, info['channels'], 6, 8),
            future=future[:, 3:].reshape(-1, info['channels'], 6, 8), source_pose=source[:, :3],
            future_encoded_pose=future[:, :3], ae_sha256=info['sha256'])
        base.save_pt(cache / (split + '.pt'), data)
        manifest['splits'][split] = dict(source_manifest['splits'][split], cache_sha256=base.file_hash(cache / (split + '.pt')))
        del template, data, lookup, source, future
        gc.collect()
    base.write_json(cache / 'manifest.json', manifest)
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    del model
    return str(cache)


@contextlib.contextmanager
def numerical_context(plan, arm, initial=None, capture=None):
    old_loader, old_model, old_panel, old_probe, old_metrics = base.load_ae, base.SpatialDenoiser, base.render_panel, base.pose_probe, base.image_metrics
    observed = {}
    def build(*args, **kwargs):
        model = old_model(*args, **kwargs)
        if initial is not None:
            model.load_state_dict(initial, strict=True)
        observed['initial_state'] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        observed['initial_sha256'] = compat.state_hash(observed['initial_state'])
        return model
    base.load_ae = loader(plan, arm)
    base.render_panel = compat.panel
    base.pose_probe = lambda *args: announce('Skipping redundant pose-probe image output; numerical training is unchanged.')
    base.SpatialDenoiser = build
    if capture is not None:
        capture.original = old_metrics
        base.image_metrics = capture.measure
    try:
        yield observed
    finally:
        base.load_ae, base.SpatialDenoiser, base.render_panel, base.pose_probe, base.image_metrics = old_loader, old_model, old_panel, old_probe, old_metrics


def train_all(plan):
    caches = {}
    common = None
    hashes = []
    for arm in ARMS:
        caches[arm] = prepare_arm(plan, arm)
        announce('TRAINING ' + arm + ': original non-SAM objective')
        settings = dict(plan['train_settings'], ae_checkpoint=plan['paths'][arm], cache=caches[arm],
            out=str(Path(plan['out']) / arm / 'model'), resume=None,
            save_every=plan['train_settings']['epochs'] + 1, preview_n=0,
            sample_steps=plan['evaluation_settings']['sample_steps'], clip_x0=plan['evaluation_settings']['clip_x0'])
        with numerical_context(plan, arm, common) as observed:
            base.train(SimpleNamespace(**settings))
        if common is None:
            common = observed['initial_state']
            base.save_pt(Path(plan['out']) / 'common_initialization.pt', common)
        hashes.append(observed['initial_sha256'])
        final = Path(settings['out']) / 'last.pt'
        payload = base.load_pt(final)
        if payload['epoch'] != plan['train_settings']['epochs']:
            raise ValueError('Incomplete training arm.')
        base.write_json(final.parent.parent / 'arm.json', dict(arm=arm, cache=caches[arm],
            checkpoint=str(final), checkpoint_sha256=base.file_hash(final), epoch=payload['epoch'],
            initial_sha256=observed['initial_sha256'], settings=settings))
        del payload
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if len(set(hashes)) != 1:
        raise ValueError('Denoiser initialization differs across arms.')
    unchanged(plan)
    base.write_json(Path(plan['out']) / 'training_complete.json', dict(arms=list(ARMS), initialization_sha256=hashes[0]))


class Capture:
    """Passive observer. It returns historical metrics untouched; it never supplies sampler inputs."""
    def __init__(self, iterations):
        self.iterations = iterations
        self.events = ['real_future', 'future_ae', 'pose_swap', 'off_0', 'on_0']
        self.events += [f'{arm}_{i}' for i in range(1, iterations + 1) for arm in ('off', 'on')]
        self.calls = 0
        self.rows = []
        self.original = None

    def measure(self, image, target, real_future, checker):
        result = self.original(image, target, real_future, checker)
        event_index = (self.calls // 2) % len(self.events)
        if self.calls % 2 == 0:
            if event_index == 0:
                self.rows.append(dict(images={}, best={}, selected={}))
            if isinstance(image, torch.Tensor):
                image = image.detach().cpu().permute(1, 2, 0).numpy()
            self.current = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
        else:
            name = self.events[event_index]
            row = self.rows[-1]
            if name in ('real_future', 'future_ae', 'pose_swap'):
                row['images'][name] = self.current
            else:
                arm, iteration = name.split('_')
                iteration = int(iteration)
                if name == 'off_0':
                    row['images']['initial'] = self.current
                for output, desired in ((arm + '_last', self.iterations), ('on_first', 1)):
                    if iteration == desired and (output != 'on_first' or arm == 'on'):
                        row['images'][output] = self.current
                key = guided.selection_key(result)  # Requested-pose metrics, never true-future metrics.
                if arm not in row['best'] or key < row['best'][arm]:
                    row['best'][arm] = key
                    row['selected'][arm] = iteration
                    row['images'][arm + '_selected'] = self.current
        self.calls += 1
        return result


def evaluate_one(plan, arm, destination=None):
    info = compat.read(Path(plan['out']) / arm / 'arm.json')
    if base.file_hash(info['checkpoint']) != info['checkpoint_sha256']:
        raise ValueError('Trained checkpoint changed.')
    out = Path(destination) if destination else Path(plan['out']) / arm / 'evaluation'
    settings = dict(plan['evaluation_settings'], ae_checkpoint=plan['paths'][arm],
        cache=info['cache'], diffusion_checkpoint=info['checkpoint'], dynamics_checkpoint=plan['dynamics'],
        project=plan['project'], out=str(out), save_n=plan['save_n'], self_test=False)
    capture = Capture(settings['iterations'])
    with numerical_context(plan, arm, capture=capture):
        guided.run(SimpleNamespace(**settings))
    records = compat.read(out / 'measurements.json')
    if len(capture.rows) != len(records) or capture.calls != 2 * len(capture.events) * len(records):
        raise ValueError('Historical measurement order changed; refusing misaligned RGB output.')
    (out / 'raw_rgb').mkdir()
    for i, (captured, record) in enumerate(zip(capture.rows, records), 1):
        if any(captured['selected'][a] != record[a + '_selected'] for a in ('off', 'on')):
            raise ValueError('Passive observer selection differs from historical selection.')
        for name in OUTPUTS:
            Image.fromarray(captured['images'][name]).save(out / 'raw_rgb' / f'pair_{i:04d}_{name}.png')
    base.write_json(out / 'capture.json', dict(frames=len(records),
        convention='Rounded RGB uint8; historical purple metrics above used original float RGB.',
        measurement_selection='Passive copy of historical requested-pose selector; all selected indices verified.'))
    return records


def evaluate_all(plan):
    unchanged(plan)
    for arm in ARMS:
        announce('FULL ORIGINAL DIFFUSION EVALUATION: ' + arm)
        evaluate_one(plan, arm)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    unchanged(plan)
    base.write_json(Path(plan['out']) / 'generation_complete.json', dict(arms=list(ARMS), sam_loaded_during_generation=False))
    report(plan)


def select(record, name, iterations):
    if name == 'initial': return record['off'][0]
    if name == 'off_last': return record['off'][iterations]
    if name == 'on_last': return record['on'][iterations]
    if name == 'on_first': return record['on'][1]
    if name in ('off_selected', 'on_selected'):
        return record[name[:3].rstrip('_')][record[name]]
    return record[name]


def report(plan):
    root = Path(plan['out'])
    records = {arm: compat.read(root / arm / 'evaluation/measurements.json') for arm in ARMS}
    original = records['original']
    for arm in ARMS:
        for a, b in zip(original, records[arm]):
            if any(a[k] != b[k] for k in ('path', 'episode', 'source_frame', 'seed', 'requested_pose', 'true_future_pose', 'shape_target')):
                raise ValueError('Evaluation inputs/noise/dynamics/shape target differ: ' + arm)
        if len(records[arm]) != len(original):
            raise ValueError('Evaluation denominators differ.')
    rows = []
    last = plan['evaluation_settings']['iterations']
    for arm in ARMS:
        for output in OUTPUTS:
            values = [select(r, output, last)['true_future'] for r in records[arm]]
            baseline = [select(r, output, last)['true_future'] for r in original]
            n = len(values)
            rows.append(dict(arm=arm, checker='legacy_purple', output=output, frames=n,
                theta_pass=sum(v['theta_ok'] for v in values), theta_percent=100 * sum(v['theta_ok'] for v in values) / n,
                xy_percent=100 * sum(v['xy_ok'] for v in values) / n,
                both_percent=100 * sum(v['all_ok'] for v in values) / n,
                missing=sum(not v['visible'] for v in values), mean_iou=float(np.mean([v['future_mask_iou'] for v in values])),
                theta_delta_pp_vs_original=100 * sum(int(v['theta_ok']) - int(b['theta_ok']) for v, b in zip(values, baseline)) / n))
    historical = compat.read(Path(plan['old_evaluation']) / 'measurements.json')
    old = {(r['path'], r['episode'], r['source_frame']): r for r in historical}
    reproduction = []
    for output in OUTPUTS:
        pairs = [(select(r, output, last)['true_future'], select(old[(r['path'], r['episode'], r['source_frame'])], output, last)['true_future']) for r in original]
        reproduction.append(dict(output=output, frames=len(pairs), same_theta_flags=sum(a['theta_ok'] == b['theta_ok'] for a, b in pairs),
            historical_theta_percent=100 * sum(b['theta_ok'] for a, b in pairs) / len(pairs),
            current_theta_percent=100 * sum(a['theta_ok'] for a, b in pairs) / len(pairs)))
    secondary = root / 'sam_posthoc.json'
    if secondary.exists():
        rows += compat.read(secondary)['rows']
    result = dict(rows=rows, historical_baseline_reproduction=reproduction, plan=plan,
        guidance_and_selection='Historical purple requested-pose checker throughout; SAM scores never reselect candidates.')
    base.write_json(root / 'comparison.json', result)
    with (root / 'comparison.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('\nMATCHED THREE-AE COMPARISON; true-future reference; missing estimates fail', flush=True)
    for row in rows:
        print(f"{row['checker']:14s} {row['arm']:13s} {row['output']:14s} theta={row['theta_percent']:.2f}% ({row['theta_pass']}/{row['frames']}); xy={row['xy_percent']:.2f}%; IoU={row['mean_iou']:.4f}", flush=True)
    print('\nHISTORICAL BASELINE CHECK: ' + json.dumps(reproduction), flush=True)
    # A compact side-by-side view for the same first pairs.
    (root / 'matched_images').mkdir(exist_ok=True)
    for i in range(1, min(plan['save_n'], len(original)) + 1):
        images, titles = [], []
        for output in ('real_future', 'future_ae', 'initial', 'on_last', 'on_selected'):
            for arm in ARMS:
                images.append(np.asarray(Image.open(root / arm / 'evaluation/raw_rgb' / f'pair_{i:04d}_{output}.png')).astype(np.float32) / 255)
                titles.append(arm + ' | ' + output)
        compat.panel(root / 'matched_images' / f'pair_{i:04d}.png', images, titles)
    target = root / 'ae_legacy_diffusion_results.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if not path.is_file() or path.suffix not in ('.json', '.jsonl', '.csv', '.png', '.md'):
                continue
            if 'raw_rgb' in path.parts:
                number = int(path.stem.split('_')[1])
                if number > plan['save_n']:
                    continue
            if 'sam_masks' in path.parts:
                continue
            archive.write(path, path.relative_to(root))
    print('Reports and matched pictures: ' + str(target), flush=True)
    return result


def sam_report(plan, checkpoint):
    """A separate command/process, after ALL generation and selection have completed."""
    root = Path(plan['out'])
    if compat.read(root / 'generation_complete.json')['arms'] != list(ARMS):
        raise ValueError('Complete all historical generation before SAM scoring.')
    if base.file_hash(checkpoint) != plan['sam']['checkpoint_sha256']:
        raise ValueError('Post-hoc SAM checkpoint differs from the recorded configuration.')
    import post_masks
    files = [root / arm / 'evaluation/measurements.json' for arm in ARMS]
    before = {str(p): base.file_hash(p) for p in files}
    sam = post_masks.SAM(checkpoint, plan['sam']['prompt'], plan['sam']['object_confidence'], root / 'sam_masks', str(base.device()))
    if sam.signature != plan['sam']:
        raise ValueError('Post-hoc SAM settings differ from existing comparison.')
    rows, all_measurements = [], {}
    for arm in ARMS:
        records = compat.read(root / arm / 'evaluation/measurements.json')
        by_output = {name: [] for name in OUTPUTS}
        details = []
        for i, record in enumerate(records, 1):
            reference, _ = sam.predict(np.asarray(Image.open(root / arm / 'evaluation/raw_rgb' / f'pair_{i:04d}_real_future.png')))
            entry = dict(path=record['path'], episode=record['episode'], source_frame=record['source_frame'], outputs={})
            for output in OUTPUTS:
                rgb = np.asarray(Image.open(root / arm / 'evaluation/raw_rgb' / f'pair_{i:04d}_{output}.png'))
                mask, candidate = sam.predict(rgb)
                pose = post_masks.mask_pose(mask)
                if pose is None:
                    x = y = theta = None
                else:
                    pose[:2] = post_masks.physical_xy(pose[:2], plan['calibration'])
                    x, y = np.abs(pose[:2] - np.asarray(record['true_future_pose'])[:2]).tolist()
                    theta = post_masks.angular_error(pose[2], record['true_future_pose'][2])
                union = (mask | reference).sum()
                value = dict(theta_ok=theta is not None and theta <= .3,
                    xy_ok=x is not None and x <= .06 and y <= .1, detected=pose is not None,
                    iou=float((mask & reference).sum() / union) if union else 1.,
                    x_err=x, y_err=y, theta_err=theta, candidate=candidate)
                value['all_ok'] = value['theta_ok'] and value['xy_ok']
                by_output[output].append(value); entry['outputs'][output] = value
            details.append(entry)
            if i % 20 == 0 or i == len(records):
                announce(f'Post-generation SAM scoring {arm}: {i}/{len(records)}')
        all_measurements[arm] = details
        for output, values in by_output.items():
            n = len(values)
            rows.append(dict(arm=arm, checker='sam_posthoc', output=output, frames=n,
                theta_pass=sum(v['theta_ok'] for v in values), theta_percent=100 * sum(v['theta_ok'] for v in values) / n,
                xy_percent=100 * sum(v['xy_ok'] for v in values) / n,
                both_percent=100 * sum(v['all_ok'] for v in values) / n,
                missing=sum(not v['detected'] for v in values), mean_iou=float(np.mean([v['iou'] for v in values])),
                theta_delta_pp_vs_original=None))
    original = {r['output']: r for r in rows if r['arm'] == 'original'}
    for row in rows:
        row['theta_delta_pp_vs_original'] = row['theta_percent'] - original[row['output']]['theta_percent']
    if any(base.file_hash(p) != before[str(p)] for p in files):
        raise ValueError('Post-hoc scoring changed historical measurements.')
    base.write_json(root / 'sam_posthoc.json', dict(rows=rows, measurements=all_measurements,
        signature=sam.signature, selection_unchanged=True,
        coordinates='Same previously validated train-only affine mapping for all SAM checker centroids; primary historical checker keeps its original coefficients.'))
    return report(plan)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('run')
    for name in ('old-cache', 'old-denoiser', 'old-evaluation', 'seg-cache', 'original-ae', 'state-ae', 'seg-ae', 'out'):
        q.add_argument('--' + name, required=True)
    q.add_argument('--save-n', type=int, default=8)
    q.add_argument('--encode-batch', type=int, default=64)
    for command in ('report', 'sam-report'):
        q = sub.add_parser(command); q.add_argument('--out', required=True)
        if command == 'sam-report': q.add_argument('--sam-checkpoint', required=True)
    a = p.parse_args()
    if a.command == 'run':
        if a.save_n < 0 or a.encode_batch < 1: p.error('Invalid output/batch count.')
        plan = setup(a); train_all(plan); evaluate_all(plan)
    else:
        plan = compat.read(Path(a.out) / 'plan.json')
        return sam_report(plan, a.sam_checkpoint) if a.command == 'sam-report' else report(plan)


if __name__ == '__main__':
    main()
