#!/usr/bin/env python3
"""Recover the failed third-arm preparation; reuse verified completed denoisers."""
import argparse
import copy
import gc
from pathlib import Path
from types import SimpleNamespace
import torch
import compat
import experiment as exp
from compat import base


def verify_completed(plan, previous, arm, common):
    """Require a completed matched arm; never treat an arbitrary checkpoint as reusable."""
    root = previous / arm
    metadata_path = root / 'arm.json'
    info = compat.read(metadata_path)
    checkpoint = root / 'model/last.pt'
    if info['arm'] != arm or Path(info['checkpoint']).resolve() != checkpoint:
        raise ValueError('Unexpected completed checkpoint for ' + arm)
    if info['checkpoint_sha256'] != base.file_hash(checkpoint):
        raise ValueError('Completed checkpoint changed: ' + arm)
    if info['initial_sha256'] != compat.state_hash(common):
        raise ValueError('Completed arm initialization differs: ' + arm)
    for key in exp.TRAIN_KEYS:
        if info['settings'][key] != plan['train_settings'][key]:
            raise ValueError('Completed arm training setting differs: ' + arm + ' / ' + key)
    if info['settings'].get('resume'):
        raise ValueError('Expected a completed from-scratch arm: ' + arm)
    expected_cache = Path(plan['old_cache']) if arm == 'original' else root / 'data'
    if Path(info['cache']).resolve() != expected_cache.resolve():
        raise ValueError('Unexpected reusable cache: ' + arm)
    manifest = base.cache_manifest(expected_cache)
    if manifest['ae']['sha256'] != plan['ae_info'][arm]['sha256']:
        raise ValueError('Reusable cache belongs to another AE: ' + arm)
    if arm == 'sam_state' and manifest['master_cache_sha256'] != base.file_hash(Path(plan['old_cache']) / 'manifest.json'):
        raise ValueError('SAM-state cache belongs to another experiment.')
    base.verify_cache_files(expected_cache, manifest, ('train', 'val', 'test'))
    payload = base.load_pt(checkpoint)
    if payload.get('format') != base.FORMAT or payload['epoch'] != plan['train_settings']['epochs'] or info['epoch'] != payload['epoch']:
        raise ValueError('Completed arm has not reached the matched final epoch: ' + arm)
    if payload['ae_sha256'] != plan['ae_info'][arm]['sha256'] or payload['cache_sha256'] != base.file_hash(expected_cache / 'manifest.json'):
        raise ValueError('Checkpoint/cache/AE mismatch: ' + arm)
    for key in exp.TRAIN_KEYS:
        if payload['settings'][key] != plan['train_settings'][key]:
            raise ValueError('Checkpoint training setting differs: ' + arm + ' / ' + key)
    if payload['settings']['ae_checkpoint'] != plan['paths'][arm] or Path(payload['settings']['cache']).resolve() != expected_cache.resolve():
        raise ValueError('Checkpoint source paths differ: ' + arm)
    config = payload['model_config']
    expected = dict(channels=plan['ae_info'][arm]['channels'],
        cond_dim=payload['normalization']['cond_mean'].shape[1],
        width=plan['train_settings']['width'], blocks=plan['train_settings']['blocks'])
    if config != expected:
        raise ValueError('Reusable model dimensions differ: ' + arm)
    for name in ('model', 'ema'):
        state = payload[name]
        if set(state) != set(common) or any(state[k].shape != common[k].shape for k in common):
            raise ValueError('Reusable model state shape differs: ' + arm)
    for name in ('model', 'ema', 'normalization'):
        if not all(bool(torch.isfinite(v).all()) for v in payload[name].values()):
            raise ValueError('Nonfinite reusable weights/statistics: ' + arm)
    files = [metadata_path, checkpoint, expected_cache / 'manifest.json']
    files += [expected_cache / (split + '.pt') for split in ('train', 'val', 'test')]
    del payload
    gc.collect()
    return info, files


def recovery_plan(previous, out, encode_batch=None):
    previous, out = Path(previous).resolve(), Path(out).resolve()
    old_plan_path = previous / 'plan.json'
    old = compat.read(old_plan_path)
    if Path(old['out']).resolve() != previous or old['arms'] != list(exp.ARMS):
        raise ValueError('Previous plan does not match this three-AE workflow.')
    roots = [previous, Path(exp.ROOT), Path(old['old_cache']), Path(old['old_evaluation'])]
    if out.exists() or any(out == p or p in out.parents or out in p.parents for p in roots):
        raise ValueError('Use a fresh recovery output separate from all source directories.')
    exp.announce('Checking saved input hashes and completed arms; no AE or denoiser is retrained yet.')
    exp.unchanged(old)
    common_path = previous / 'common_initialization.pt'
    common = base.load_pt(common_path)
    reused, extra = {}, [old_plan_path, common_path]
    for arm in ('original', 'sam_state'):
        exp.announce('Verifying completed denoiser: ' + arm)
        reused[arm], files = verify_completed(old, previous, arm, common)
        extra += files
    protection = exp.protected_files(extra)
    plan = copy.deepcopy(old)
    plan['out'] = str(out)
    if encode_batch is not None:
        if encode_batch < 1: raise ValueError('Encoding batch must be positive.')
        plan['encode_batch'] = encode_batch
    plan['protected_files'] += [entry for entry in protection if entry not in plan['protected_files']]
    plan['provenance'] = compat.read(exp.ROOT / 'PROVENANCE.json')
    plan['recovery'] = dict(previous_run=str(previous), reused_arms=['original', 'sam_state'],
        trained_arm='sam_seg_pose', common_initialization_sha256=compat.state_hash(common),
        changes='Float64 affine arithmetic; one encoding per round-trip check; separate coordinate and controlled-precision RGB diagnostics. No failed-run model or data is overwritten.',
        cause='Original guard did not record which equality/tolerance failed; real-run measured checks are required before assigning a cause.',
        segmentation_adapter_version=2)
    out.mkdir(parents=True)
    base.write_json(out / 'plan.json', plan)
    base.save_pt(out / 'common_initialization.pt', common)
    for arm, info in reused.items():
        (out / arm).mkdir()
        copy_info = dict(info, reused_from=str(previous / arm), reuse='Verified fixed-final-epoch checkpoint; read-only.')
        base.write_json(out / arm / 'arm.json', copy_info)
        exp.announce('REUSING ' + arm + ': ' + info['checkpoint'])
    return plan, common


def train_remaining(plan, common):
    arm = 'sam_seg_pose'
    base.seed_all(plan['train_settings']['seed'])
    cache = exp.prepare_arm(plan, arm)
    exp.announce('TRAINING ONLY sam_seg_pose: original non-SAM objective')
    settings = dict(plan['train_settings'], ae_checkpoint=plan['paths'][arm], cache=cache,
        out=str(Path(plan['out']) / arm / 'model'), resume=None,
        save_every=plan['train_settings']['epochs'] + 1, preview_n=0,
        sample_steps=plan['evaluation_settings']['sample_steps'], clip_x0=plan['evaluation_settings']['clip_x0'])
    with exp.numerical_context(plan, arm, common) as observed:
        base.train(SimpleNamespace(**settings))
    if observed['initial_sha256'] != compat.state_hash(common):
        raise ValueError('Recovered arm initialization differs from completed arms.')
    final = Path(settings['out']) / 'last.pt'
    payload = base.load_pt(final)
    if payload['epoch'] != plan['train_settings']['epochs']:
        raise ValueError('Recovered arm did not finish all training epochs.')
    base.write_json(final.parent.parent / 'arm.json', dict(arm=arm, cache=cache,
        checkpoint=str(final), checkpoint_sha256=base.file_hash(final), epoch=payload['epoch'],
        initial_sha256=observed['initial_sha256'], settings=settings))
    del payload
    gc.collect()
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    exp.unchanged(plan)
    base.write_json(Path(plan['out']) / 'training_complete.json', dict(arms=list(exp.ARMS),
        initialization_sha256=observed['initial_sha256'], reused_arms=['original', 'sam_state']))


def recover(previous, out, encode_batch=None):
    plan, common = recovery_plan(previous, out, encode_batch)
    train_remaining(plan, common)
    exp.evaluate_all(plan)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-run', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--encode-batch', type=int)
    args = parser.parse_args()
    recover(args.previous_run, args.out, args.encode_batch)


if __name__ == '__main__': main()
