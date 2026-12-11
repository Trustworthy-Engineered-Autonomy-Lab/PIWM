#!/usr/bin/env python3
"""V2 visual sanity check: GT-pose/predicted-pose reconstruction and theta interventions."""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'spatial_ae'))
from train_lander_spatial_ae import SpatialLanderAE
from train_lander_spatial_ae_v2 import PoseAEV2

BASE=Path('/blue/iruchkin/anish.mannem/spatial_comparison')
p=argparse.ArgumentParser()
p.add_argument('--data',type=Path,default=Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz'))
p.add_argument('--split',type=Path,default=BASE/'baseline_final_recovery_01/split_indices.npz')
p.add_argument('--v1',type=Path,default=BASE/'frozen_baseline/spatial_ae_epoch20.pt')
p.add_argument('--v2',type=Path,default=BASE/'spatial_ae_v2_pose_v1/v2_best.pt')
p.add_argument('--out',type=Path,default=BASE/'spatial_ae_v2_evaluation')
p.add_argument('--samples',type=int,default=12)
a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
c1=torch.load(a.v1,map_location='cpu',weights_only=False)
c2=torch.load(a.v2,map_location='cpu',weights_only=False)
channels=c1['model_state_dict']['appearance_head.weight'].shape[0]
v1=SpatialLanderAE(channels);v1.load_state_dict(c1['model_state_dict']);v1=v1.to(device).eval()
v2=PoseAEV2(v1);v2.load_state_dict(c2['model_state_dict'],strict=True);v2=v2.to(device).eval()
with np.load(a.split) as f: ids=np.random.default_rng(42).choice(f['val'],min(a.samples,len(f['val'])),replace=False)
with np.load(a.data) as f:
    frames=f['frame'][ids].astype('float32'); states=f['state'][ids][:,[0,1,2]].astype('float32')
if frames.max()>1:frames/=255.
images=torch.from_numpy(frames).permute(0,3,1,2).to(device)
state=torch.from_numpy(states).to(device)
with torch.no_grad():
    pred,app=v2.encode(images)
    v1out=v1(images)[0]
    gtout,gtbg,gtalpha,gtxy=v2.decode(state,app,True)
    predout,predbg,predalpha,predxy=v2.decode(pred,app,True)
    theta_outputs=[]
    for offset in [-90,-45,0,45,90]:
        pose=state.clone();pose[:,2]+=np.deg2rad(offset)
        theta_outputs.append(v2.decode(pose,app))

def arr(x):return x.detach().cpu().permute(0,2,3,1).numpy()
original=frames; recon1=arr(v1out); recon_gt=arr(gtout);recon_pred=arr(predout)
alpha=gtalpha.detach().cpu().numpy()
outputs=[arr(x) for x in theta_outputs]
rows=[]
for i,idx in enumerate(ids):
    rows.append({'index':int(idx),'v1_mse':float(np.mean((recon1[i]-original[i])**2)),
        'v2_gt_pose_mse':float(np.mean((recon_gt[i]-original[i])**2)),
        'v2_pred_pose_mse':float(np.mean((recon_pred[i]-original[i])**2)),
        'gt_alpha_mean':float(alpha[i].mean()),
        'theta_minus90_mae_vs_zero':float(np.mean(np.abs(outputs[0][i]-outputs[2][i]))),
        'theta_plus90_mae_vs_zero':float(np.mean(np.abs(outputs[4][i]-outputs[2][i]))),
        'encoded_theta_abs_error_rad':float(abs(np.arctan2(np.sin(float(pred[i,2]-state[i,2])),np.cos(float(pred[i,2]-state[i,2])))))} )
with (a.out/'v2_sample_metrics.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
summary={'checkpoint_epoch':c2['epoch'],'samples':len(rows),**{key+'_mean':float(np.mean([r[key] for r in rows])) for key in rows[0] if key!='index'}}
(a.out/'v2_sample_summary.json').write_text(json.dumps(summary,indent=2))
fig,axes=plt.subplots(len(ids),5,figsize=(15,2.5*len(ids)),squeeze=False)
cols=[original,recon1,recon_gt,recon_pred,np.repeat(alpha.transpose(0,2,3,1),3,axis=-1)]
for j,title in enumerate(['Original','V1','V2 GT pose','V2 predicted pose','V2 sprite alpha']):axes[0,j].set_title(title)
for i in range(len(ids)):
    for j in range(5):axes[i,j].imshow(np.clip(cols[j][i],0,1));axes[i,j].axis('off')
    axes[i,0].set_ylabel(str(ids[i]))
fig.tight_layout();fig.savefig(a.out/'v2_reconstruction_grid.png',dpi=140);plt.close(fig)
fig,axes=plt.subplots(len(ids),6,figsize=(18,2.5*len(ids)),squeeze=False)
cols=[original]+outputs
for j,title in enumerate(['Original','-90°','-45°','0°','+45°','+90°']):axes[0,j].set_title(title)
for i in range(len(ids)):
    for j in range(6):axes[i,j].imshow(np.clip(cols[j][i],0,1));axes[i,j].axis('off')
fig.tight_layout();fig.savefig(a.out/'v2_theta_intervention_grid.png',dpi=140);plt.close(fig)
print(json.dumps(summary,indent=2));print('Saved evaluation to',a.out)
print('WARNING: this is a 12-frame sanity check, not a full-validation benchmark.')
