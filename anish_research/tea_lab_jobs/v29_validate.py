from pathlib import Path
import json, math, ast, sys
import numpy as np
from scipy.ndimage import label, binary_dilation, binary_closing, distance_transform_edt
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path('/blue/iruchkin/anish.mannem/spatial_comparison')
DATA=Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz')
SPLIT=ROOT/'baseline_final_recovery_01/split_indices.npz'
OUT=ROOT/'v2_9_validation'; OUT.mkdir(parents=True,exist_ok=True)
W=np.array([[1.1102196,.0015192702],[.00071605487,-1.1165155]])
B=np.array([-.00523388,.47027433])

def world_to_pixel(x,y):
    q=np.tanh(W@np.array([x,y])+B)
    return np.array([(q[0]+1)*64-.5,(q[1]+1)*48-.5])

def core_mask(im):
    rgb=np.rint(np.clip(im,0,1)*255).astype(np.uint8)
    r,g,b=[rgb[...,k].astype(np.int16) for k in range(3)]
    purple=(b>100)&(b>g+20)&(r>50)&(r<220)
    lab,n=label(purple)
    if not n:return None
    counts=np.bincount(lab.ravel());counts[0]=0
    j=int(np.argmax(counts))
    if counts[j]<20:return None
    return lab==j

def center(im):
    core=core_mask(im)
    if core is None:return None
    yy,xx=np.where(core)
    return np.array([xx.mean(),yy.mean()])

def foreground_mask(im):
    core=core_mask(im)
    if core is None:return None
    yy,xx=np.where(core)
    if xx.min()<18 or xx.max()>=im.shape[1]-18 or yy.min()<18 or yy.max()>=im.shape[0]-18:return None
    rgb=np.rint(np.clip(im,0,1)*255).astype(np.uint8)
    r,g,b=[rgb[...,k].astype(np.int16) for k in range(3)]
    nearby=binary_dilation(core,iterations=5)
    colored=(((r>45)|(g>45)|(b>45)) &
        (np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])>18))
    mask=binary_dilation(binary_closing(core|(nearby&colored),iterations=1),iterations=4)
    if np.any(mask&(im[...,0]>.90)&(im[...,1]>.90)):return None
    return mask

def restore(im,mask):
    _,ix=distance_transform_edt(mask,return_indices=True)
    bg=im.copy();bg[mask]=im[ix[0][mask],ix[1][mask]]
    return bg

def sprite_from_image(im,mask):
    yy,xx=np.where(mask)
    y0,y1=int(yy.min()),int(yy.max())+1
    x0,x1=int(xx.min()),int(xx.max())+1
    return (im[y0:y1,x0:x1].copy(),mask[y0:y1,x0:x1].astype(np.float32),
            (x0+x1-1)/2,(y0+y1-1)/2)

def paste(bg,sprite,alpha,cx,cy):
    out=bg.copy();h,w=alpha.shape;H,W=out.shape[:2]
    x0=int(round(cx-(w-1)/2));y0=int(round(cy-(h-1)/2))
    xa,xb=max(0,x0),min(W,x0+w);ya,yb=max(0,y0),min(H,y0+h)
    if xa>=xb or ya>=yb:return out
    sx,sy=xa-x0,ya-y0
    a=alpha[sy:sy+yb-ya,sx:sx+xb-xa,None]
    fg=sprite[sy:sy+yb-ya,sx:sx+xb-xa]
    out[ya:yb,xa:xb]=out[ya:yb,xa:xb]*(1-a)+fg*a
    return out

def angle_error(a,b):
    return abs((a-b+math.pi)%(2*math.pi)-math.pi)*180/math.pi

# Load estimator from the existing personal diagnostic without executing its top-level code.
def load_theta_estimator():
    source=Path.home()/'tea-lab-jobs/checker_v2_diagnostic.py'
    if not source.exists():return None,'diagnostic script missing'
    try:
        from constraint_checker import segment_lander,extract_theta
        tree=ast.parse(source.read_text())
        node=next(n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) and n.name=='estimate_candidates')
        ns={'np':np,'math':math,'segment_lander':segment_lander,'extract_theta':extract_theta}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),ns)
        return ns['estimate_candidates'],None
    except Exception as e:return None,repr(e)

theta_fn,theta_load_error=load_theta_estimator()
with np.load(SPLIT) as f:ids=f['val'].copy()
# Read each compressed array once. Avoid per-frame npz decompression.
with np.load(DATA) as f:
    frames=f['frame'][ids]
    states=f['state'][ids,:3].astype(float)
frames=frames.astype(np.float32)
if frames.max()>1.5:frames/=255.
frames=np.clip(frames[...,:3],0,1)

# Original-frame calibration on the full split.
records=[];failed=0
for i,(im,state) in enumerate(zip(frames,states)):
    c=center(im)
    if c is None:failed+=1;continue
    x,y,theta=state
    pred=world_to_pixel(x,y)
    records.append({'idx':int(ids[i]),'x':float(x),'y':float(y),'theta':float(theta),
                    'res_x':float(c[0]-pred[0]),'res_y':float(c[1]-pred[1])})
    if (i+1)%500==0:print('Original calibration',i+1,'/',len(ids),flush=True)

r=np.array([[a['res_x'],a['res_y']] for a in records])
y=np.array([a['y'] for a in records]);theta=np.array([a['theta'] for a in records])
fig,ax=plt.subplots(1,3,figsize=(15,4))
ax[0].hist(r[:,1],bins=45);ax[0].set(title='Y residual distribution',xlabel='Detected - predicted (px)')
ax[1].scatter(y,r[:,1],s=2,alpha=.3);ax[1].set(title='Y residual vs world Y',xlabel='World Y',ylabel='Y residual (px)')
ax[2].scatter(theta,r[:,1],s=2,alpha=.3);ax[2].set(title='Y residual vs theta',xlabel='Theta (rad)',ylabel='Y residual (px)')
fig.tight_layout();fig.savefig(OUT/'v29_y_error_analysis.png',dpi=170);plt.close(fig)

# Evaluate real transformed composites on 32 evenly spaced eligible frames.
eligible=[i for i,im in enumerate(frames) if foreground_mask(im) is not None]
selected=[eligible[j] for j in np.unique(np.linspace(0,len(eligible)-1,min(32,len(eligible)),dtype=int))] if eligible else []
rows=[];examples=[]
for i in selected:
    im=frames[i];x,y,theta0=states[i]
    mask=foreground_mask(im);bg=restore(im,mask)
    sprite,alpha,cx,cy=sprite_from_image(im,mask)
    source=world_to_pixel(x,y)
    panels={'original':im,'clean_background':bg}
    for name,dx in [('left',-.3),('right',.3)]:
        d=world_to_pixel(x+dx,y)-source
        panels[name]=paste(bg,sprite,alpha,cx+d[0],cy+d[1])
    panels['rotate_clockwise_90']=paste(bg,np.rot90(sprite,k=-1),np.rot90(alpha,k=-1),cx,cy)
    c0=center(im)
    for name in ['left','right','rotate_clockwise_90']:
        transformed=panels[name];c1=center(transformed)
        dx={'left':-.3,'right':.3,'rotate_clockwise_90':0}[name]
        expected=world_to_pixel(x+dx,y)-source
        item={'index':int(ids[i]),'transform':name,'world_x':float(x),'world_y':float(y),
              'world_theta':float(theta0),'expected_delta_px':expected.tolist(),
              'detected_delta_px':(c1-c0).tolist() if c1 is not None and c0 is not None else None,
              'delta_residual_px':(c1-c0-expected).tolist() if c1 is not None and c0 is not None else None}
        if theta_fn is not None and name=='rotate_clockwise_90':
            try:
                cand=theta_fn(transformed)
                est=cand.get('tip_width') if isinstance(cand,dict) else None
                if est is not None and np.isfinite(float(est)):
                    item['theta_estimated_rad']=float(est)
                    item['theta_error_if_plus90_deg']=angle_error(float(est),theta0+math.pi/2)
                    item['theta_error_if_minus90_deg']=angle_error(float(est),theta0-math.pi/2)
            except Exception as e:item['theta_error_message']=str(e)
        rows.append(item)
    if len(examples)<8:examples.append((int(ids[i]),panels))

if examples:
    fig,axes=plt.subplots(len(examples),5,figsize=(16,2.7*len(examples)),squeeze=False)
    keys=['original','clean_background','left','right','rotate_clockwise_90']
    for j,(idx,p) in enumerate(examples):
        for k,key in enumerate(keys):
            axes[j,k].imshow(p[key],interpolation='nearest');axes[j,k].axis('off')
            if j==0:axes[j,k].set_title(key.replace('_',' '),fontsize=10)
            if k==0:axes[j,k].set_ylabel(str(idx))
    fig.tight_layout();fig.savefig(OUT/'v29_transformed_validation.png',dpi=170);plt.close(fig)

# Show largest original-position residuals and missed detections as diagnostic cases.
worst=sorted(records,key=lambda a:abs(a['res_y']),reverse=True)[:6]
failed_ids=[i for i,im in enumerate(frames) if center(im) is None][:6]
fig,axes=plt.subplots(2,6,figsize=(15,5))
index_lookup={int(idx):i for i,idx in enumerate(ids)}
for k,a in enumerate(worst):
    axes[0,k].imshow(frames[index_lookup[a['idx']]]);axes[0,k].set_title(f"Y residual {a['res_y']:.1f}px",fontsize=9)
for k,i in enumerate(failed_ids):
    axes[1,k].imshow(frames[i]);axes[1,k].set_title(f'Detection failed: {int(ids[i])}',fontsize=9)
for a in axes.ravel():a.axis('off')
fig.tight_layout();fig.savefig(OUT/'v29_failure_cases.png',dpi=170);plt.close(fig)

def stats(v):
    a=np.asarray(v,dtype=float)
    if not len(a):return None
    return {'count':len(a),'mean':float(np.mean(a)),'median':float(np.median(a)),
            'p90':float(np.percentile(a,90)),'p95':float(np.percentile(a,95))}
trans_res=[np.linalg.norm(a['delta_residual_px']) for a in rows if a['delta_residual_px'] is not None]
theta_plus=[a['theta_error_if_plus90_deg'] for a in rows if 'theta_error_if_plus90_deg' in a]
theta_minus=[a['theta_error_if_minus90_deg'] for a in rows if 'theta_error_if_minus90_deg' in a]
report={'experiment':'V2.9 geometry diagnostics and transformed-composite checks',
 'validation_frames':len(ids),'original_detected':len(records),'original_detection_rate':len(records)/len(ids),
 'original_x_abs_error_px':stats(np.abs(r[:,0])),'original_y_abs_error_px':stats(np.abs(r[:,1])),
 'original_signed_y_mean_px':float(np.mean(r[:,1])),
 'transformed_source_frames':len(selected),'transformed_cases':len(rows),
 'transformed_detected_displacement_residual_px':stats(trans_res),
 'rotated_theta_error_plus90_deg':stats(theta_plus),'rotated_theta_error_minus90_deg':stats(theta_minus),
 'theta_estimator_loading_error':theta_load_error,
 'limitations':['V2.9 measures sprite-centroid displacement, not simulator-certified world position.',
                'Original purple centroid may differ from physical pivot.',
                'Rotated sprite theta sign must be calibrated; both signs reported.',
                'Background filling is nearest-neighbor compositing, not learned generation.',
                'Only a subset of eligible frames is transformed; selection excludes edge-clipped cases.',
                'Transformed theta uses a heuristic detector and may fail on rotation.']}
(OUT/'v29_geometry_report.json').write_text(json.dumps(report,indent=2))
(OUT/'v29_transformed_cases.json').write_text(json.dumps(rows,indent=2))
print(json.dumps(report,indent=2),flush=True)
print('Saved outputs in',OUT,flush=True)
