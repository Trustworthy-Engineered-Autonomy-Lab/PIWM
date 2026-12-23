"""Validation only: fixed source cohorts, old RGB checker, and mask-pose diagnostics."""
import math
import numpy as np
import torch
import common as h
from segmentation_pose import predict,SegmentationPoseSpatialAE
from reconstruction_eval.mask_tools import theta_from_mask
import constraint_checker as checker


def angle(predicted,truth):
    if predicted is None or not np.isfinite(predicted):return None
    return float(abs(np.arctan2(np.sin(predicted-truth),np.cos(predicted-truth))))


def cohorts(rows):
    return [('all_labeled',rows),('source_detectable',[r for r in rows if r['source_detectable']]),
        ('eligible',[r for r in rows if r['valid']]),
        ('eligible_near',[r for r in rows if r['valid'] and r['near']]),
        ('eligible_far',[r for r in rows if r['valid'] and not r['near']])]


def summarize(rows):
    groups={}
    for name,selected in cohorts(rows):
        def average(key):
            values=[r[key] for r in selected if r[key] is not None]
            return float(np.mean(values)) if values else None
        n=len(selected)
        passed=sum(r['theta_error'] is not None and r['theta_error']<=.3 for r in selected)
        lp=sum(r['latent_theta_error'] is not None and r['latent_theta_error']<=.3 for r in selected)
        xy=sum(r['physical_x_error'] is not None and r['physical_x_error']<=.06 and r['physical_y_error']<=.10 for r in selected)
        groups[name]=dict(frames=n,theta_pass=passed,theta_rate=passed/n if n else None,
            missing_theta=sum(r['theta_error'] is None for r in selected),mean_iou=average('iou'),rgb_bce=average('rgb_bce'),
            latent_theta_pass=lp,latent_theta_rate=lp/n if n else None,
            latent_theta_missing=sum(r['latent_theta_error'] is None for r in selected),
            latent_physical_x_mae=average('latent_physical_x_error'),latent_physical_y_mae=average('latent_physical_y_error'),
            mask_pose_x_mae_pixels_vs_sam=average('mask_pose_x_error_pixels'),mask_pose_y_mae_pixels_vs_sam=average('mask_pose_y_error_pixels'),
            reconstruction_centroid_x_mae_pixels=average('centroid_x_error'),reconstruction_centroid_y_mae_pixels=average('centroid_y_error'),
            reconstruction_physical_x_mae=average('physical_x_error'),reconstruction_physical_y_mae=average('physical_y_error'),
            reconstruction_xy_pass=xy,reconstruction_xy_rate=xy/n if n else None,
            mask_head_iou_vs_sam=average('mask_head_iou'),mask_head_theta_mean_error_deg=average('mask_head_theta_error_deg'),
            labeled_segmentation_frames=sum(r['mask_head_iou'] is not None for r in selected))
    return groups


def evaluate(model,dataset,loader,device,source_meta):
    model.eval();rows=[]
    with torch.inference_mode():
        for cpu in loader:
            rgb,latent,logits=predict(model,cpu['image'].to(device))
            errors=torch.nn.functional.binary_cross_entropy(rgb,cpu['image'].to(device),reduction='none').mean((1,2,3)).cpu().numpy()
            pixels=rgb.permute(0,2,3,1).cpu().numpy();values=latent.cpu().numpy()
            heads=(logits[:,0].sigmoid()>.5).cpu().numpy() if logits is not None else None
            for j,index in enumerate(cpu['index'].tolist()):
                meta=source_meta[index];truth=dataset.states[index]
                source=h.rgb_array(dataset.images[index]);tm=h.base.hard_mask(source);pm=h.base.hard_mask(pixels[j])
                union=int((tm|pm).sum());pred_theta=checker.extract_theta(pixels[j]);pred_xy=checker.extract_xy(pixels[j])
                latent_available=heads is None or heads[j].sum()>=20
                center_errors=[None,None]
                if tm.any() and pm.any():
                    ty,tx=np.where(tm);py,px=np.where(pm)
                    center_errors=[abs(float(tx.mean()-px.mean())),abs(float(ty.mean()-py.mean()))]
                mask_xy=[None,None];mask_iou=mask_error=None
                if heads is not None and bool(cpu['valid'][j]):
                    target=cpu['mask'][j].numpy().astype(bool);yy,xx=np.where(target)
                    if latent_available:
                        cx=(float(values[j,0])+1)*127/2;cy=(1-float(values[j,1]))*95/2
                        mask_xy=[abs(cx-float(xx.mean())),abs(cy-float(yy.mean()))]
                    mu=int((heads[j]|target).sum());mask_iou=float((heads[j]&target).sum()/mu) if mu else 1.
                    hard_theta=theta_from_mask(heads[j])[0];err=angle(hard_theta,float(truth[2]))
                    mask_error=math.degrees(err) if err is not None else None
                physical_latent=(np.abs(values[j,:2]-truth[:2]).tolist() if heads is None else [None,None])
                rows.append(dict(index=index,valid=meta['valid'],near=meta['near'],source_detectable=meta['source_detectable'],
                    true_theta=float(truth[2]),theta_error=angle(pred_theta,float(truth[2])),
                    iou=float((tm&pm).sum()/union) if union else 1.,rgb_bce=float(errors[j]),
                    latent_theta_error=angle(float(values[j,2]),float(truth[2])) if latent_available else None,
                    latent_physical_x_error=physical_latent[0],latent_physical_y_error=physical_latent[1],
                    mask_pose_x_error_pixels=mask_xy[0],mask_pose_y_error_pixels=mask_xy[1],
                    centroid_x_error=center_errors[0],centroid_y_error=center_errors[1],
                    physical_x_error=abs(float(pred_xy[0])-float(truth[0])) if pred_xy is not None else None,
                    physical_y_error=abs(float(pred_xy[1])-float(truth[1])) if pred_xy is not None else None,
                    mask_head_iou=mask_iou,mask_head_theta_error_deg=mask_error,
                    mask_head_pixels=int(heads[j].sum()) if heads is not None else None))
    return summarize(rows),rows
