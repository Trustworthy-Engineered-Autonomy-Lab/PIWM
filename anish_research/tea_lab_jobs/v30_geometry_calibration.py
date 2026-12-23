#!/usr/bin/env python3
"""V3.0: holdout-calibrated mapping from LunarLander state to detected sprite centroid.
Does not modify original datasets, checkpoints, or prior outputs.
"""
import argparse, json
from pathlib import Path
import numpy as np
from scipy.ndimage import label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DATA='/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz'
SPLIT='/blue/iruchkin/anish.mannem/spatial_comparison/baseline_final_recovery_01/split_indices.npz'
OUT='/blue/iruchkin/anish.mannem/spatial_comparison/v3_0_geometry_calibration'
W=np.array([[1.1102196,0.0015192702],[0.00071605487,-1.1165155]],dtype=float)
B=np.array([-0.00523388,0.47027433],dtype=float)

def old_mapping(states):
    xy=np.tanh(states[:,:2]@W.T+B)
    return np.column_stack(((xy[:,0]+1)*64-.5,(xy[:,1]+1)*48-.5))

def detect_center(im):
    if im.dtype==np.uint8:
        rgb=im
    else:
        rgb=(np.clip(im,0,1)*255).astype(np.uint8)
    r,g,b=[rgb[...,k].astype(np.int16) for k in range(3)]
    purple=(b>100)&(b>g+20)&(r>50)&(r<220)
    components,n=label(purple)
    if n==0:return None
    sizes=np.bincount(components.ravel());sizes[0]=0
    k=int(np.argmax(sizes))
    if sizes[k]<20:return None
    yy,xx=np.where(components==k)
    # Mirrors V2.9-style centroid, including clipped cases; analyze failures separately.
    return np.array([xx.mean(),yy.mean()],dtype=float)

def design(states,kind):
    x,y=states[:,0],states[:,1]
    if kind=='offset':return np.ones((len(y),1))
    if kind=='affine':return np.column_stack((np.ones(len(y)),x,y))
    if kind=='cubic_y':return np.column_stack((np.ones(len(y)),x,y,y*y,y*y*y))
    if kind=='cubic_xy':return np.column_stack((np.ones(len(y)),x,y,x*x,x*y,y*y,x**3,y**3))
    raise ValueError(kind)

def metrics(err):
    a=np.abs(err)
    return dict(count=int(len(a)),mean=float(np.mean(a)),median=float(np.median(a)),p90=float(np.percentile(a,90)),p95=float(np.percentile(a,95)),max=float(np.max(a)),bias=float(np.mean(err)))

def fit_predict(states,base,actual,cal,test,kind):
    # Fit corrections to V2.4, not to source images used in the evaluation subset.
    A=design(states,kind)
    correction=np.linalg.lstsq(A[cal],actual[cal]-base[cal],rcond=None)[0]
    return base[test]+A[test]@correction,correction

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',default=DATA)
    p.add_argument('--split',default=SPLIT)
    p.add_argument('--out',default=OUT)
    p.add_argument('--seed',type=int,default=20261117)
    p.add_argument('--calibration-fraction',type=float,default=.6)
    args=p.parse_args()
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    with np.load(args.split) as s: ids=np.asarray(s['val'],dtype=np.int64)
    print(f'Loading {len(ids)} frames in one batch...',flush=True)
    with np.load(args.data) as d:
        images=d['frame'][ids]
        states=np.asarray(d['state'][ids,:3],dtype=np.float64)
    centers=[]; valid=[];clipped=[]
    for i,img in enumerate(images):
        c=detect_center(img)
        if c is not None:
            valid.append(i);centers.append(c)
            clipped.append(bool(c[1]<8 or c[1]>87 or c[0]<8 or c[0]>119))
        if (i+1)%500==0:print(f'Detected {i+1}/{len(ids)}',flush=True)
    valid=np.asarray(valid,dtype=int)
    if len(valid)<100:raise RuntimeError('Too few detections; check dataset format and mask thresholds')
    states=states[valid]; actual=np.asarray(centers); original_ids=ids[valid]
    base=old_mapping(states)
    rng=np.random.default_rng(args.seed)
    permutation=rng.permutation(len(valid))
    ncal=int(len(valid)*args.calibration_fraction)
    cal,test=permutation[:ncal],permutation[ncal:]
    print(f'Calibration {len(cal)}, held-out test {len(test)}',flush=True)
    models={}
    predictions={}
    for kind in ['baseline','offset','affine','cubic_y','cubic_xy']:
        if kind=='baseline':pred=base[test];coef=None
        else:pred,coef=fit_predict(states,base,actual,cal,test,kind)
        predictions[kind]=pred
        err=actual[test]-pred
        models[kind]={
            'x':metrics(err[:,0]),'y':metrics(err[:,1]),
            'euclidean':metrics(np.linalg.norm(err,axis=1)),
            'coefficients':None if coef is None else coef.tolist()
        }
    # Model choice only on calibration subset via inner train/selection split.
    inner=rng.permutation(cal)
    split=int(.75*len(inner));train,select=inner[:split],inner[split:]
    scores={}
    for kind in ['offset','affine','cubic_y','cubic_xy']:
        pred,_=fit_predict(states,base,actual,train,select,kind)
        scores[kind]=float(np.median(np.abs(actual[select,1]-pred[:,1])))
    winner=min(scores,key=scores.get)
    report={
        'experiment':'V3.0 held-out geometry calibration',
        'all_validation_frames':int(len(ids)),
        'detected_frames':int(len(valid)),
        'detection_rate':float(len(valid)/len(ids)),
        'potential_edge_clipped_detected':int(sum(clipped)),
        'calibration_frames':int(len(cal)),
        'held_out_test_frames':int(len(test)),
        'seed':args.seed,
        'model_selection_inner_calibration_median_abs_y':scores,
        'selected_model':winner,
        'test_metrics':models,
        'limitations':[
            'Target is purple-mask centroid, not simulator-certified physical pivot.',
            'V2.4 mapping constants are fixed from prior run.',
            'Model selection uses calibration-only subset; test metrics are held out.',
            'Some detected frames may contain clipped or imperfect lander masks.',
            'This experiment does not generate images or validate diffusion.',
            'Related frames from the same trajectory may occur in both splits; trajectory-level split is preferable if trajectory IDs are available.'
        ]
    }
    (out/'v30_geometry_report.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(out/'v30_test_predictions.npz',dataset_indices=original_ids[test],states=states[test],detected_centers=actual[test],**{'pred_'+k:v for k,v in predictions.items()})
    fig,ax=plt.subplots(1,2,figsize=(13,4.8))
    for kind in ['baseline','affine','cubic_y',winner]:
        residual=actual[test,1]-predictions[kind][:,1]
        ax[0].scatter(states[test,1],residual,s=3,alpha=.18,label=kind)
    ax[0].axhline(0,color='black',lw=1);ax[0].set(xlabel='World Y',ylabel='Detected - predicted Y (px)',title='Held-out vertical residual')
    ax[0].legend()
    labels=list(models)
    ax[1].bar(np.arange(len(labels)),[models[k]['y']['median'] for k in labels],label='median')
    ax[1].plot(np.arange(len(labels)),[models[k]['y']['p95'] for k in labels],marker='o',color='black',label='p95')
    ax[1].set_xticks(np.arange(len(labels)),labels,rotation=25,ha='right')
    ax[1].set(ylabel='Absolute Y residual (px)',title='Held-out Y error: median and p95');ax[1].legend()
    fig.tight_layout();fig.savefig(out/'v30_y_calibration_comparison.png',dpi=180);plt.close(fig)
    print(json.dumps({'selected_model':winner,'baseline_test_y':models['baseline']['y'],'selected_test_y':models[winner]['y'],'baseline_test_x':models['baseline']['x'],'selected_test_x':models[winner]['x']},indent=2),flush=True)
    print('Saved to',out,flush=True)

if __name__=='__main__':main()
