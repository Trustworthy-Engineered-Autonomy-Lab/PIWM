#!/usr/bin/env python3
"""Evaluation only: SAM pixel cutoffs, source-mask theta, and AE latent/reconstruction theta."""
import argparse
import csv
import faulthandler
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import zipfile

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).resolve().parent / 'dependencies'))
import constraint_checker as checker


def stage(message):
    print(f'[stage] {message}',flush=True)


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    if not rows:
        raise ValueError('Cannot write an empty diagnostic table.')
    with Path(path).open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def rgb(frame):
    image = frame.astype(np.float32)
    if frame.dtype == np.uint8:
        image /= 255
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('Expected uint8 RGB or finite float RGB in [0,1].')
    return image


def purple_mask(image):
    pixels = (np.clip(image, 0, 1) * 255).astype(np.uint8).astype(np.int16)
    r, g, b = pixels.transpose(2, 0, 1)
    return (b > 100) & (b > g + 20) & (r > 50) & (r < 220)


def mask_metadata(mask):
    # Exactly the preceding AE's source cohort rule, applied ONCE to source purple masks.
    y, x = np.where(mask)
    count = len(x)
    near = count >= 20 and float(y.mean()) / mask.shape[0] >= .65
    x0 = int(np.clip(round(float(x.mean()) - 16), 0, mask.shape[1] - 32)) if count else 0
    y0 = int(np.clip(round(float(y.mean()) - 16), 0, mask.shape[0] - 32)) if count else 0
    clipped = bool(count and (x.min() == 0 or y.min() == 0 or x.max() == mask.shape[1]-1 or y.max() == mask.shape[0]-1))
    valid = bool(count >= 20 and not clipped and x.min() >= x0+2 and x.max() < x0+30
                 and y.min() >= y0+2 and y.max() < y0+30)
    return dict(valid=valid, near=bool(near), count=count, clipped=clipped)


def theta_from_mask(mask):
    """Original checker's covariance/skew geometry, operating directly on binary pixels."""
    ys, xs = np.where(mask)
    if len(xs) < checker.MIN_PIXELS:
        return None, None
    cx, cy = xs.mean(), ys.mean()
    points = np.stack([xs-cx, -(ys-cy)], axis=1).astype(np.float64)
    values, vectors = np.linalg.eigh(np.cov(points.T))
    axis = vectors[:, np.argmin(values)]
    projections = points @ axis
    shape_skew = skew(projections)
    if abs(shape_skew) >= checker.SKEW_THRESHOLD:
        head = axis if shape_skew > 0 else -axis
    else:
        positive, negative = projections > 0, projections < 0
        yp = (ys-cy)[positive].mean() if positive.sum() > 0 else 0
        yn = (ys-cy)[negative].mean() if negative.sum() > 0 else 0
        head = -axis if yp > yn else axis
    angle = np.arctan2(head[1], head[0]) - np.pi/2
    angle = float(np.arctan2(np.sin(angle), np.cos(angle)))
    anisotropy = float((values.max()-values.min()) / max(float(values.sum()), 1e-12))
    return angle if np.isfinite(angle) else None, anisotropy


def circular_error(predicted, target):
    if predicted is None or not np.isfinite(predicted):
        return None
    return float(abs(np.arctan2(np.sin(predicted-target), np.cos(predicted-target))))


def threshold_tag(value):
    return 'sam_pixel_' + format(value, '.6g')


def choose_candidate(probabilities, scores, lowest_cutoff):
    """Freeze the candidate across cutoffs; first match the cache's nonempty-0.5 rule."""
    if len(scores) == 0:
        return -1, False
    nonempty = np.flatnonzero((probabilities > .5).reshape(len(scores), -1).any(1))
    baseline_nonempty = bool(len(nonempty))
    if not baseline_nonempty:
        nonempty = np.flatnonzero((probabilities > lowest_cutoff).reshape(len(scores), -1).any(1))
    if not len(nonempty):
        return -1, False
    return int(nonempty[np.argmax(scores[nonempty])]), baseline_nonempty


def unpack_probabilities(output):
    # The official processor names this masks_logits, but returns SIGMOID probabilities.
    if 'masks_logits' not in output:
        raise ValueError('SAM processor did not return masks_logits probabilities. Do not substitute hard masks.')
    probabilities = output['masks_logits'].detach().float().cpu().numpy()
    scores = output['scores'].detach().float().cpu().numpy().reshape(-1)
    probabilities = probabilities.reshape(len(scores), 96, 128)
    hard = output['masks'].detach().cpu().numpy().reshape(len(scores), 96, 128)
    if not np.isfinite(probabilities).all() or not np.isfinite(scores).all():
        raise ValueError('SAM returned nonfinite predictions.')
    if probabilities.size and (probabilities.min() < 0 or probabilities.max() > 1):
        raise ValueError('masks_logits are not probabilities in [0,1]; this processor API differs.')
    if not np.array_equal(hard, probabilities > .5):
        raise ValueError('Processor hard masks differ from probability >0.5; inspect the installed API.')
    return probabilities, scores


def row_for(method, frame, truth, meta, predicted, mask=None, reference=None):
    predicted = float(predicted) if predicted is not None and np.isfinite(predicted) else None
    error = circular_error(predicted, truth)
    axis = min(error, np.pi-error) if error is not None else None
    iou = None
    area, own_eligible, anisotropy = None, None, None
    if mask is not None:
        area = int(mask.sum())
        own_eligible = mask_metadata(mask)['valid']
        _, anisotropy = theta_from_mask(mask)
        if reference is not None and reference.sum() >= 20:
            union = int((mask | reference).sum())
            iou = float((mask & reference).sum() / union) if union else 1.
    return dict(method=method, frame_index=int(frame), true_theta=float(truth),
                source_eligible=meta['valid'], source_near=meta['near'], source_detectable=meta['detectable'],
                predicted_theta=predicted, theta_error_rad=error, axis_error_rad=axis,
                theta_pass=error is not None and error <= .3,
                axis_pass=axis is not None and axis <= .3,
                mask_pixels=area, mask_own_eligible=own_eligible, mask_anisotropy=anisotropy,
                iou_vs_source_purple_mask=iou)


def groups(rows):
    return [('all_labeled', rows),
            ('source_detectable', [r for r in rows if r['source_detectable']]),
            ('eligible', [r for r in rows if r['source_eligible']]),
            ('eligible_near', [r for r in rows if r['source_eligible'] and r['source_near']]),
            ('eligible_far', [r for r in rows if r['source_eligible'] and not r['source_near']])]


def summarize(method, rows):
    result = []
    for name, selected in groups(rows):
        count = len(selected)
        def mean(key):
            values = [r[key] for r in selected if r[key] is not None]
            return float(np.mean(values)) if values else None
        errors = [r['theta_error_rad'] for r in selected if r['theta_error_rad'] is not None]
        available = len(errors)
        passed = sum(r['theta_pass'] for r in selected)
        result.append(dict(method=method, group=name, frames=count, theta_available=available,
            theta_pass=passed, theta_rate=passed/count if count else None,
            theta_rate_among_available=passed/available if available else None,
            missing_theta=count-available, axis_pass=sum(r['axis_pass'] for r in selected),
            axis_rate=sum(r['axis_pass'] for r in selected)/count if count else None,
            mean_theta_error_deg=math.degrees(float(np.mean(errors))) if errors else None,
            median_theta_error_deg=math.degrees(float(np.median(errors))) if errors else None,
            mean_iou_vs_source_purple_mask=mean('iou_vs_source_purple_mask'),
            mean_mask_pixels=mean('mask_pixels'), mean_mask_anisotropy=mean('mask_anisotropy')))
    return result


def load_inputs(args):
    with np.load(args.data, allow_pickle=False) as data:
        images, states = data['frame'], data['state']
    if images.ndim != 4 or images.shape[1:] != (96,128,3) or images.dtype != np.uint8 and not np.issubdtype(images.dtype,np.floating):
        raise ValueError('Expected N,96,128,3 uint8 or float RGB frames.')
    if states.ndim != 2 or len(states) != len(images) or states.shape[1] < 3 or not np.isfinite(states[:,:3]).all():
        raise ValueError('Need finite x,y,theta labels in state columns 0,1,2.')
    with np.load(args.split, allow_pickle=False) as split:
        train, validation = split['train'], split['validation']
    if any(a.ndim != 1 or not np.issubdtype(a.dtype,np.integer) or len(a) == 0 for a in (train,validation)):
        raise ValueError('Invalid saved train/validation split.')
    if not np.array_equal(np.sort(np.concatenate([train,validation])),np.arange(len(images))):
        raise ValueError('Original split does not partition the data.')
    cache = Path(args.cache)
    settings = json.loads((cache/'settings.json').read_text())
    complete = json.loads((cache/'complete.json').read_text())
    hashes = dict(data_sha256=sha(args.data), split_sha256=sha(args.split), sam_checkpoint_sha256=sha(args.sam_checkpoint))
    if complete['settings_sha256'] != sha(cache/'settings.json') or any(settings.get(k) != v for k,v in hashes.items()):
        raise ValueError('Original cache, dataset, split or SAM checkpoint does not match.')
    if settings['prompt'] != args.prompt or settings['confidence'] != args.object_confidence:
        raise ValueError('Keep the original prompt/object confidence to isolate pixel-threshold changes.')
    # Ordinary reads turn storage/truncation errors into Python IO errors instead of
    # relying on page faults against shared-filesystem memory mappings.
    masks = np.load(cache/'masks.npy', allow_pickle=False)
    found = np.load(cache/'found.npy', allow_pickle=False)
    processed = np.load(cache/'processed.npy', allow_pickle=False)
    if masks.shape != (len(images),96,128) or masks.dtype != np.bool_ or found.shape != (len(images),) or found.dtype != np.bool_ or processed.shape != found.shape or not processed.all():
        raise ValueError('Original SAM cache is incomplete or incompatible.')
    selected = validation.copy()
    if args.count and args.count < len(selected):
        selected = np.random.default_rng(args.seed).choice(selected,size=args.count,replace=False)
    selected = np.sort(selected)
    return images, states, selected, masks, found, dict(hashes, cache_settings_sha256=sha(cache/'settings.json'))


def run_sam(args, images, indices, source_meta, references, cached_masks, cached_found, torch):
    stage('Importing SAM modules')
    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    stage(f'Loading SAM model from {args.sam_checkpoint}')
    model = build_sam3_image_model(checkpoint_path=args.sam_checkpoint,load_from_HF=False,device='cuda',eval_mode=True)
    model.requires_grad_(False).eval()
    torch.cuda.synchronize()
    stage('SAM model loaded on GPU')
    processor = Sam3Processor(model,device='cuda',confidence_threshold=args.object_confidence)
    root = Path(args.out)
    probs = np.zeros((len(indices),96,128),dtype=np.float32)
    stage(f'Allocated {probs.nbytes/(1<<20):.1f} MiB of ordinary RAM for probabilities; no mapped output file')
    records = []
    methods = {threshold_tag(t): [] for t in args.pixel_thresholds}
    cache_exact = 0
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        for position, frame in enumerate(indices):
            if position==0:
                stage(f'Encoding first validation image (frame {frame})')
            state = processor.set_image(Image.fromarray(np.rint(rgb(images[frame])*255).astype(np.uint8)))
            if position==0:
                torch.cuda.synchronize()
                stage('First image encoded; running text-prompt prediction')
            output = processor.set_text_prompt(state=state,prompt=args.prompt)
            if position==0:
                torch.cuda.synchronize()
                stage('First SAM prediction returned; validating probabilities')
            candidates, candidate_scores = unpack_probabilities(output)
            chosen, baseline_nonempty = choose_candidate(candidates,candidate_scores,min(args.pixel_thresholds))
            probability = candidates[chosen] if chosen >= 0 else np.zeros((96,128),np.float32)
            probs[position] = probability
            score = float(candidate_scores[chosen]) if chosen >= 0 else None
            baseline = probability > .5
            exact = bool(np.array_equal(baseline,cached_masks[frame]))
            cache_exact += exact
            records.append(dict(frame_index=int(frame), candidate_count=len(candidate_scores),
                selected_candidate=chosen, selected_score=score, baseline_nonempty=baseline_nonempty,
                original_cache_found=bool(cached_found[frame]), cache_mask_exact_match_at_0p5=exact))
            for cutoff in args.pixel_thresholds:
                mask = probability > cutoff
                predicted, _ = theta_from_mask(mask)
                method = threshold_tag(cutoff)
                row = row_for(method,frame,float(args._states[frame,2]),source_meta[int(frame)],predicted,mask,references[int(frame)])
                row.update(selected_candidate=chosen,selected_score=score,object_candidate_count=len(candidate_scores))
                methods[method].append(row)
            if position<3 or (position+1)%50 == 0 or position+1 == len(indices):
                print(f'SAM pixel diagnostic: {position+1}/{len(indices)} validation frames',flush=True)
    stage('SAM inference complete; writing small diagnostic tables')
    write_csv(root/'sam_candidates.csv',records)
    write_json(root/'probabilities_complete.json',dict(frames=len(indices),dtype='float32',shape=list(probs.shape),
        probability_storage='ordinary RAM only; no probability array file is written',
        processor_file_sha256=sha(inspect.getfile(Sam3Processor)), cache_0p5_exact_matches=cache_exact,
        candidate_rule='Highest-score nonempty at 0.5, matching old cache; if none, highest-score nonempty at lowest studied pixel cutoff. One candidate fixed across all cutoffs.',
        probability_note='Official masks_logits are sigmoid probabilities. API range and hard-mask consistency checked. Unknown candidates stored as zeros; use selected_candidate flags.'))
    del model,processor
    torch.cuda.empty_cache()
    return methods, probs, records


def evaluate_ae(args, label, checkpoint, images, states, indices, meta, references, torch, device='cuda'):
    stage(f'Evaluating existing {label} AE checkpoint')
    from train_lander_spatial_ae import load_spatial
    payload = torch.load(checkpoint,map_location='cpu',weights_only=False)
    settings = payload.get('settings',{})
    if any(settings.get(k) != args._hashes[k] for k in ('data_sha256','split_sha256')):
        raise ValueError(f'{label}: checkpoint dataset/split differs from this diagnostic.')
    model, epoch = load_spatial(checkpoint,device)
    model.requires_grad_(False).eval()
    output = {label+'_latent': [], label+'_reconstruction': []}
    with torch.inference_mode():
        for start in range(0,len(indices),args.batch_size):
            ids = indices[start:start+args.batch_size]
            batch = torch.from_numpy(np.stack([rgb(images[i]) for i in ids])).permute(0,3,1,2).contiguous().to(device)
            reconstruction, latent = model(batch)
            if not torch.isfinite(reconstruction).all() or not torch.isfinite(latent).all():
                raise RuntimeError(f'{label}: nonfinite AE outputs.')
            latent_theta = latent[:,2].float().cpu().numpy()
            predicted_rgb = reconstruction.permute(0,2,3,1).float().cpu().numpy()
            for j, frame in enumerate(ids):
                metadata = meta[int(frame)]
                truth = float(states[frame,2])
                output[label+'_latent'].append(row_for(label+'_latent',frame,truth,metadata,float(latent_theta[j])))
                mask = purple_mask(predicted_rgb[j])
                predicted = checker.extract_theta(predicted_rgb[j])
                output[label+'_reconstruction'].append(row_for(label+'_reconstruction',frame,truth,metadata,
                    float(predicted) if predicted is not None else None,mask,references[int(frame)]))
    fresh = next(r for r in summarize(label+'_reconstruction',output[label+'_reconstruction']) if r['group']=='eligible')
    expected = payload.get('validation',{}).get('eligible',{})
    provenance = dict(checkpoint=str(Path(checkpoint).resolve()),sha256=sha(checkpoint),epoch=epoch,
                     measured_eligible_theta_pass=fresh['theta_pass'],measured_eligible_frames=fresh['frames'],
                     checkpoint_saved_eligible_theta_pass=expected.get('theta_pass'),
                     checkpoint_saved_eligible_frames=expected.get('frames'),
                     matches_saved_counts=fresh['theta_pass']==expected.get('theta_pass') and fresh['frames']==expected.get('frames'))
    write_json(Path(args.out)/(label+'_checkpoint_check.json'),provenance)
    print(f'{label}: latent and reconstruction theta measured; matches saved reconstruction counts: {provenance["matches_saved_counts"]}',flush=True)
    del model,payload
    if str(device).startswith('cuda'):
        torch.cuda.empty_cache()
    return output


def make_panels(args, images, states, indices, meta, references, probabilities, sam_methods):
    root = Path(args.out)
    baseline = {r['frame_index']: r for r in sam_methods[threshold_tag(.5)]}
    rng = np.random.default_rng(args.seed)
    chosen = []
    for near in (False,True):
        ids = [int(i) for i in indices if meta[int(i)]['valid'] and meta[int(i)]['near']==near]
        if ids: chosen += rng.choice(ids,size=min(6,len(ids)),replace=False).tolist()
    paired = {}
    for cutoff in args.pixel_thresholds:
        table = {r['frame_index']:r for r in sam_methods[threshold_tag(cutoff)]}
        gained = [int(i) for i in indices if meta[int(i)]['valid'] and table[int(i)]['theta_pass'] and not baseline[int(i)]['theta_pass']]
        lost = [int(i) for i in indices if meta[int(i)]['valid'] and not table[int(i)]['theta_pass'] and baseline[int(i)]['theta_pass']]
        paired[str(cutoff)] = dict(eligible_gained_vs_0p5=len(gained),eligible_lost_vs_0p5=len(lost),
                                  gained_frame_indices=gained,lost_frame_indices=lost)
        chosen += gained[:8]+lost[:8]
    write_json(root/'paired_cutoff_changes.json',paired)
    lookup = {int(i):j for j,i in enumerate(indices)}
    folder = root/'previews';folder.mkdir()
    for frame in dict.fromkeys(chosen):
        source = rgb(images[frame]); reference = references[frame]
        mask_list = [('Source RGB',None,None),('Source purple reference',reference,checker.extract_theta(source))]
        probability = probabilities[lookup[frame]]
        for cutoff in args.pixel_thresholds:
            mask = probability > cutoff
            mask_list.append((f'SAM pixels >{cutoff:g}',mask,theta_from_mask(mask)[0]))
        y,x = np.where(reference)
        x0=int(np.clip(round(x.mean())-16,0,96));y0=int(np.clip(round(y.mean())-12,0,72))
        canvas=Image.new('RGB',(256*len(mask_list),454),'white');draw=ImageDraw.Draw(canvas)
        draw.text((5,3),f'Validation frame {frame}; true theta={math.degrees(float(states[frame,2])):.1f} deg; object confidence={args.object_confidence}',fill='black')
        for j,(label,mask,predicted) in enumerate(mask_list):
            error=circular_error(predicted,float(states[frame,2]))
            detail=f'{math.degrees(error):.1f} deg error' if error is not None else 'no mask theta'
            draw.text((j*256+4,22),label,fill='black')
            draw.text((j*256+4,37),detail if mask is not None else 'Original pixels',fill='black')
            overlay=source.copy()
            if mask is not None:
                overlay[mask]=.75*overlay[mask]+.25*np.array([0.,1.,0.])
                boundary=mask & ~binary_erosion(mask)
                overlay[boundary]=np.array([0.,1.,0.])
            top=Image.fromarray(np.rint(np.clip(overlay,0,1)*255).astype(np.uint8))
            bottom=Image.fromarray((np.repeat(mask[...,None],3,2)*255).astype(np.uint8)) if mask is not None else Image.fromarray(np.rint(source*255).astype(np.uint8))
            for image,ypos in [(top,60),(bottom,258)]:
                canvas.paste(image.crop((x0,y0,x0+32,y0+24)).resize((256,192),Image.Resampling.NEAREST),(j*256,ypos))
        canvas.save(folder/f'frame_{frame}.png')


def main():
    faulthandler.enable(all_threads=True)
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','split','cache','sam-checkpoint','out'):
        p.add_argument('--'+key,required=True)
    p.add_argument('--control-ae');p.add_argument('--sam-rgb-ae')
    p.add_argument('--skip-ae',action='store_true')
    p.add_argument('--object-confidence',type=float,default=.2)
    p.add_argument('--pixel-thresholds',type=float,nargs='+',default=[.3,.4,.5])
    p.add_argument('--prompt',default='purple spacecraft with landing legs')
    p.add_argument('--count',type=int,default=0,help='0 uses all validation frames.')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--batch-size',type=int,default=32)
    args=p.parse_args()
    if args.count<0 or args.batch_size<1 or not 0<args.object_confidence<1:
        p.error('Invalid count, batch size or object confidence.')
    if .5 not in args.pixel_thresholds or len(set(args.pixel_thresholds))!=len(args.pixel_thresholds) or any(not 0<t<1 for t in args.pixel_thresholds):
        p.error('Use distinct pixel thresholds in (0,1), including the 0.5 baseline.')
    if Path(args.out).exists():p.error('Output exists; choose a new directory.')
    if not args.skip_ae and not all((args.control_ae,args.sam_rgb_ae)):
        p.error('Supply both AE checkpoints, or --skip-ae for source-mask diagnostics only.')
    import torch
    if not torch.cuda.is_available():p.error('Submit the Slurm GPU job; CUDA is unavailable.')
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    stage('Reading dataset and original SAM cache into RAM and checking hashes')
    images,states,indices,cached_masks,cached_found,hashes=load_inputs(args)
    if not args.skip_ae:
        for label,path in [('control',args.control_ae),('sam_rgb_w1',args.sam_rgb_ae)]:
            stage(f'Checking {label} AE metadata')
            payload=torch.load(path,map_location='cpu',weights_only=False)
            settings=payload.get('settings',{})
            if payload.get('architecture')!='SpatialLanderAE' or any(settings.get(k)!=hashes[k] for k in ('data_sha256','split_sha256')):
                raise ValueError(f'{label}: checkpoint architecture or dataset/split differs from this diagnostic.')
            del payload
    root=Path(args.out);root.mkdir(parents=True)
    np.save(root/'frame_indices.npy',indices)
    config=dict(vars(args),**hashes,script_sha256=sha(__file__),checker_sha256=sha(checker.__file__),
        revision='2-no-memmap',sam_checkpoint_original_path=os.environ.get('PIWM_SAM_CHECKPOINT_SOURCE',args.sam_checkpoint),
        state_columns=[0,1,2],validation_frames=len(indices),torch_version=torch.__version__,
        gpu=torch.cuda.get_device_name(),training=False,
        notes='Fixed source cohorts. Missing theta fails the fixed-denominator rate. Axis ignores a 180-degree heading reversal. Purple-mask IoU is agreement with a heuristic reference, not segmentation ground truth.')
    write_json(root/'settings.json',config)
    args._states,args._hashes=states,hashes
    references={int(i):purple_mask(rgb(images[i])) for i in indices}
    meta={int(i):dict(mask_metadata(references[int(i)]),detectable=checker.extract_theta(rgb(images[i])) is not None) for i in indices}
    source=[row_for('source_purple',i,float(states[i,2]),meta[int(i)],checker.extract_theta(rgb(images[i])),references[int(i)],references[int(i)]) for i in indices]
    print(f'GPU: {torch.cuda.get_device_name()}; evaluating {len(indices)} validation frames; source eligible={sum(m["valid"] for m in meta.values())}',flush=True)
    methods,probabilities,candidate_records=run_sam(args,images,indices,meta,references,cached_masks,cached_found,torch)
    all_methods={'source_purple':source,**methods}
    if not args.skip_ae:
        all_methods.update(evaluate_ae(args,'control',args.control_ae,images,states,indices,meta,references,torch))
        all_methods.update(evaluate_ae(args,'sam_rgb_w1',args.sam_rgb_ae,images,states,indices,meta,references,torch))
    summary=[]
    for method,rows in all_methods.items():
        summary += summarize(method,rows)
    write_csv(root/'theta_summary.csv',summary)
    # All methods share one schema; SAM-only candidate details are saved separately.
    fieldnames=list(source[0])
    write_csv(root/'theta_per_frame.csv',[{k:r[k] for k in fieldnames} for rows in all_methods.values() for r in rows])
    stage('Writing mask comparison panels')
    make_panels(args,images,states,indices,meta,references,probabilities,methods)
    write_json(root/'summary.json',dict(metrics=summary,
        cache_0p5_exact_match_frames=sum(r['cache_mask_exact_match_at_0p5'] for r in candidate_records),
        frames=len(indices),training=False,
        interpretation='Source-mask theta evaluates a mask plus the fixed geometry estimator, not a hard ceiling on AE performance. Latent theta and reconstructed-image theta are distinct measurements. Existing AE checkpoints are evaluated; no training is performed.'))
    print('\nEligible validation theta diagnostics:',flush=True)
    for row in summary:
        if row['group']=='eligible':
            rate=f'{100*row["theta_rate"]:.2f}%' if row['theta_rate'] is not None else 'N/A'
            axis=f'{100*row["axis_rate"]:.2f}%' if row['axis_rate'] is not None else 'N/A'
            print(f'{row["method"]}: theta={row["theta_pass"]}/{row["frames"]} ({rate}); '
                  f'axis={axis}; missing theta={row["missing_theta"]}',flush=True)
    print('\nNear/far (screen-position groups):',flush=True)
    for row in summary:
        if row['group'] in ('eligible_near','eligible_far'):
            value=f'{100*row["theta_rate"]:.2f}%' if row['theta_rate'] is not None else 'N/A'
            print(f'{row["method"]} {row["group"]}: {row["theta_pass"]}/{row["frames"]} ({value})',flush=True)
    archive=root/'sam_pixel_diagnostic_results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in root.rglob('*'):
            if path.is_file() and (path.suffix in ('.json','.csv','.png') or path.name=='frame_indices.npy'):
                z.write(path,path.relative_to(root))
    print(f'Reports/images: {archive}',flush=True)


if __name__=='__main__':
    main()
