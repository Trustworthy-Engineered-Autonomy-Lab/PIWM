#!/usr/bin/env python3
"""V3.1: held-out calibrated LunarLander compositing and image-level checks.
No learned pixel generation. Original datasets/checkpoints are read-only.
"""
import ast, json, math, sys
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, binary_closing, distance_transform_edt, label
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/blue/iruchkin/anish.mannem/spatial_comparison')
DATA=Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz')
REPORT=ROOT/'v3_0_geometry_calibration/v30_geometry_report.json'
TEST=ROOT/'v3_0_geometry_calibration/v30_test_predictions.npz'
OUT=ROOT/'v3_1_calibrated_composites'
W=np.array([[1.1102196,.0015192702],[.00071605487,-1.1165155]])
B=np.array([-.00523388,.47027433])

def design(s):
    x,y=s[:,0],s[:,1]
    return np.column_stack((np.ones(len(y)),x,y,x*x,x*y,y*y,x**3,y**3))

def mapped(s,coef):
    xy=np.tanh(s[:,:2]@W.T+B)
    base=np.column_stack(((xy[:,0]+1)*64-.5,(xy[:,1]+1)*48-.5))
    return base+design(s)@coef

def rgb8(im):
    if im.dtype==np.uint8:return im[...,:3]
    v=np.asarray(im[...,:3]);return np.clip(v*255 if v.max()<=1.01 else v,0,255).astype(np.uint8)

def purple_core(im):
    r,g,b=[im[...,k].astype(np.int16) for k in range(3)]
    purple=(b>100)&(b>g+20)&(r>50)&(r<220)
    comp,n=label(purple)
    if n==0:return None
    sizes=np.bincount(comp.ravel());sizes[0]=0;k=int(np.argmax(sizes))
    if sizes[k]<20:return None
    return comp==k

def center(im):
    core=purple_core(im)
    if core is None:return None
    yy,xx=np.where(core)
    return np.array([xx.mean(),yy.mean()])

def mask_for_sprite(im):
    core=purple_core(im)
    if core is None:return None
    yy,xx=np.where(core)
    # Exclude edge-clipped and near-terrain examples for controlled evaluation.
    if xx.min()<18 or xx.max()>=im.shape[1]-18 or yy.min()<18 or yy.max()>=im.shape[0]-18:return None
    r,g,b=[im[...,k].astype(np.int16) for k in range(3)]
    near=binary_dilation(core,iterations=5)
    colored=((np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])>18)&((r>45)|(g>45)|(b>45)))
    mask=binary_dilation(binary_closing(core|(near&colored),iterations=1),iterations=4)
    if np.any(mask & (r>230)&(g>230)):return None
    return mask

def clean_background(im,mask):
    _,ind=distance_transform_edt(mask,return_indices=True)
    out=im.copy();out[mask]=im[ind[0][mask],ind[1][mask]]
    return out

def sprite(im,mask):
    yy,xx=np.where(mask);y0,y1=yy.min(),yy.max()+1;x0,x1=xx.min(),xx.max()+1
    return im[y0:y1,x0:x1],mask[y0:y1,x0:x1].astype(float),(x0+x1-1)/2,(y0+y1-1)/2

def paste(bg,fg,alpha,cx,cy):
    out=bg.copy();h,w=alpha.shape;H,W=bg.shape[:2]
    x0=int(round(cx-(w-1)/2));y0=int(round(cy-(h-1)/2))
    xa,xb=max(x0,0),min(x0+w,W);ya,yb=max(y0,0),min(y0+h,H)
    if xa>=xb or ya>=yb:return out
    a=alpha[ya-y0:yb-y0,xa-x0:xb-x0,None]
    f=fg[ya-y0:yb-y0,xa-x0:xb-x0]
    out[ya:yb,xa:xb]=(out[ya:yb,xa:xb].astype(float)*(1-a)+f*a).astype(np.uint8)
    return out

def summary(vals):
    if not vals:return {'count':0}
    a=np.asarray(vals,float)
    return {'count':len(a),'mean':float(a.mean()),'median':float(np.median(a)),
            'p90':float(np.percentile(a,90)),'p95':float(np.percentile(a,95)),'max':float(a.max())}

def theta_estimator():
    # Reuse the exact V2.8 tip-width estimator; do not silently substitute a new one.
    import constraint_checker as cc
    path=Path.home()/'tea-lab-jobs/checker_v2_diagnostic.py'
    tree=ast.parse(path.read_text())
    f=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='estimate_candidates')
    env={'np':np,'math':math,'segment_lander':cc.segment_lander,'extract_theta':cc.extract_theta}
    exec(compile(ast.Module(body=[f],type_ignores=[]),str(path),'exec'),env)
    return env['estimate_candidates']

def angle_error(a,b):
    return abs(math.degrees(math.atan2(math.sin(a-b),math.cos(a-b))))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rep=json.loads(REPORT.read_text())
    assert rep['selected_model']=='cubic_xy', 'Expected selected cubic_xy model'
    coef=np.asarray(rep['test_metrics']['cubic_xy']['coefficients'],float)
    with np.load(TEST) as p:
        ids=p['dataset_indices'].astype(int)
        states=p['states'].astype(float)
    # Load compressed arrays exactly once; avoid per-frame NPZ decompression.
    with np.load(DATA) as d:
        frames=d['frame'][ids]
    try:theta_fn=theta_estimator();theta_issue=None
    except Exception as e:theta_fn=None;theta_issue=f'{type(e).__name__}: {e}'
    rng=np.random.default_rng(20261118)
    order=rng.permutation(len(ids))
    cases=[];failed={'mask_or_edge':0,'destination_clipped':0,'detector':0,'theta_estimator':0}
    for j in order:
        im=rgb8(frames[j]);s=states[j];m=mask_for_sprite(im)
        if m is None:failed['mask_or_edge']+=1;continue
        fg,a,cx,cy=sprite(im,m);bg=clean_background(im,m)
        src=center(im)
        if src is None:failed['detector']+=1;continue
        original_target=mapped(s[None,:],coef)[0]
        transforms=[]
        for name,dx,dy,rotation in [('left',-.3,0,False),('right',.3,0,False),('up',0,.2,False),('clockwise_90',0,0,True)]:
            target_state=s.copy();target_state[0]+=dx;target_state[1]+=dy
            if rotation:target_state[2]-=np.pi/2
            expected=mapped(target_state[None,:],coef)[0]
            # Calibrated relative shift, retaining the source's measured centroid offset.
            delta=expected-original_target
            if rotation:
                fg2=np.rot90(fg,k=-1);a2=np.rot90(a,k=-1)
            else:fg2,a2=fg,a
            tx,ty=cx+delta[0],cy+delta[1]
            if tx<15 or tx>112 or ty<15 or ty>80:
                failed['destination_clipped']+=1;continue
            output=paste(bg,fg2,a2,tx,ty)
            detected=center(output)
            if detected is None:
                failed['detector']+=1;continue
            # Absolute residual uses learned centroid target; displacement residual uses source detection.
            absolute=float(np.linalg.norm(detected-expected))
            displacement=float(np.linalg.norm((detected-src)-delta))
            theta_err=None
            if rotation and theta_fn is not None:
                try:
                    prediction=theta_fn(output.astype(np.float32)/255.)['tip_width']
                    if prediction is not None:theta_err=angle_error(float(prediction),float(target_state[2]))
                    else:failed['theta_estimator']+=1
                except Exception:failed['theta_estimator']+=1
            transforms.append({'name':name,'image':output,'absolute_error_px':absolute,
                               'displacement_error_px':displacement,'theta_error_deg':theta_err,
                               'target_state':target_state.tolist(),'detected_xy':detected.tolist(),
                               'calibrated_xy':expected.tolist()})
        if len(transforms)==4:
            cases.append({'index':int(ids[j]),'original':im,'background':bg,'state':s.tolist(),
                          'transforms':transforms})
        if len(cases)>=32:break
    if not cases:raise RuntimeError('No fully valid transformed examples; inspect masks and clipping constraints')
    values={name:[] for name in ['left','right','up','clockwise_90']}
    displacements={name:[] for name in values};rot=[]
    for c in cases:
        for t in c['transforms']:
            values[t['name']].append(t['absolute_error_px']);displacements[t['name']].append(t['displacement_error_px'])
            if t['theta_error_deg'] is not None:rot.append(t['theta_error_deg'])
    result={'experiment':'V3.1 calibrated compositing held-out test subset',
            'v30_selected_model':'cubic_xy','v30_test_frame_pool':len(ids),
            'selected_source_frames':len(cases),'transformed_cases':sum(len(c['transforms']) for c in cases),
            'absolute_centroid_residual_px':{k:summary(v) for k,v in values.items()},
            'displacement_residual_px':{k:summary(v) for k,v in displacements.items()},
            'clockwise_minus90_theta_error_deg':summary(rot),
            'theta_estimator_loading_error':theta_issue,'skipped_counts_during_selection':failed,
            'examples':[{'dataset_index':c['index'],'state':c['state'],'transformations':[
                {k:v for k,v in t.items() if k!='image'} for t in c['transforms']]} for c in cases],
            'limitations':['Only held-out V3.0 test IDs are used; these may share trajectories with calibration IDs.',
                           'Calibrated targets are detected purple centroids, not simulator-certified physical pivots.',
                           'Position is evaluated using the same color-based detector as calibration; not independent.',
                           '32 eligible examples selected; selection excludes clipped and near-terrain cases.',
                           'Background uses nearest-neighbor inpainting; foreground uses extracted pixels, not neural generation.',
                           'Theta is measured with a heuristic estimator; missed estimates must be counted.',
                           'Rotation is about sprite crop center, not a verified physical pivot.']}
    (OUT/'v31_validation_report.json').write_text(json.dumps(result,indent=2))
    n=min(8,len(cases));fig,axs=plt.subplots(n,6,figsize=(17,2.7*n),squeeze=False)
    labels=['Original','Clean background','Left X−0.3','Right X+0.3','Up Y+0.2','Clockwise 90°']
    for row,c in enumerate(cases[:n]):
        panels=[c['original'],c['background']]+[t['image'] for t in c['transforms']]
        for col,p in enumerate(panels):
            axs[row,col].imshow(p,interpolation='nearest');axs[row,col].axis('off')
            if row==0:axs[row,col].set_title(labels[col],fontsize=10)
            if col==0:axs[row,col].set_ylabel(str(c['index']),fontsize=9)
    fig.tight_layout();fig.savefig(OUT/'v31_calibrated_composites.png',dpi=180);plt.close(fig)
    print(json.dumps({k:v for k,v in result.items() if k not in ('examples','limitations')},indent=2),flush=True)
    print('Saved',OUT,flush=True)
if __name__=='__main__':main()
