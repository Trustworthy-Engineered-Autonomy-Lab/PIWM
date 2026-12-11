#!/usr/bin/env python3
"""Checkpoint-only strength ablation for Foreground Diffusion V1; no training."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import foreground_diffusion_v1 as v1

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--max-batches',type=int,default=0)
    p.add_argument('--out',type=Path,default=v1.OUT/'ablation')
    p.add_argument('--scales',type=float,nargs='+',default=[0.,0.05,0.1,0.25,0.5,1.])
    args=p.parse_args()
    if 0. not in args.scales: raise ValueError('Include scale 0 as baseline control')
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('Submit via GPU Slurm job')
    spatial=v1.load_spatial(device)
    net=v1.ResidualDenoiser().to(device).eval()
    ck=torch.load(v1.OUT/'last.pt',map_location='cpu',weights_only=False)
    assert ck.get('architecture')=='ResidualDenoiserV1'
    net.load_state_dict(ck['model_state_dict'],strict=True)
    loader=DataLoader(v1.Frames(v1.DATA,v1.SPLIT,'val'),batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True)
    ab=v1.schedule(device)
    sums={str(s):{'full_mse':0.,'alpha_region_mae':0.,'purple_proxy_mae':0.,'outside_alpha_change_mae':0.} for s in args.scales}
    diagnostics={'true_residual_abs_mean':0.,'sampled_residual_abs_mean':0.,'true_residual_rms':0.,'sampled_residual_rms':0.,'sampled_true_residual_cosine':0.,'sampled_true_residual_cosine_count':0}
    count=0
    for idx,(images,states) in enumerate(loader):
        if args.max_batches and idx>=args.max_batches: break
        images=images.to(device,non_blocking=True);states=states.to(device,non_blocking=True)
        baseline,alpha,xy,cond,true_res=v1.prepare(spatial,images,states)
        sampled=v1.sample(net,cond,ab,args.steps,seed=123+idx)
        gate=cond[:,3:4]
        correction=v1.paste_patch(sampled*gate,xy)
        proxy=v1.purple_mask(images)
        n=len(images)
        diagnostics['true_residual_abs_mean']+=true_res.abs().mean((1,2,3)).sum().item()
        diagnostics['sampled_residual_abs_mean']+=sampled.abs().mean((1,2,3)).sum().item()
        diagnostics['true_residual_rms']+=true_res.square().mean((1,2,3)).sqrt().sum().item()
        diagnostics['sampled_residual_rms']+=sampled.square().mean((1,2,3)).sqrt().sum().item()
        flat_a=sampled.flatten(1);flat_b=true_res.flatten(1)
        norms=flat_a.norm(dim=1)*flat_b.norm(dim=1)
        valid=norms>1e-8
        diagnostics['sampled_true_residual_cosine']+=((flat_a*flat_b).sum(dim=1)[valid]/norms[valid]).sum().item()
        diagnostics['sampled_true_residual_cosine_count']+=valid.sum().item()
        for scale in args.scales:
            refined=(baseline+scale*correction).clamp(0,1)
            err=(refined-images).abs()
            dest=sums[str(scale)]
            dest['full_mse']+=((refined-images)**2).mean((1,2,3)).sum().item()
            dest['alpha_region_mae']+=((err*alpha).sum((1,2,3))/(3*alpha.sum((1,2,3)).clamp_min(1))).sum().item()
            dest['purple_proxy_mae']+=((err*proxy).sum((1,2,3))/(3*proxy.sum((1,2,3)).clamp_min(1))).sum().item()
            dest['outside_alpha_change_mae']+=(((refined-baseline).abs()*(1-alpha)).mean((1,2,3))).sum().item()
        count+=n
    if not count: raise RuntimeError('No validation samples processed')
    metrics={s:{k:v/count for k,v in row.items()} for s,row in sums.items()}
    diag={k:(v/diagnostics['sampled_true_residual_cosine_count'] if k=='sampled_true_residual_cosine' else v/count) for k,v in diagnostics.items() if k!='sampled_true_residual_cosine_count'}
    base=metrics['0.0']
    for s,row in metrics.items():
        for k in ('full_mse','alpha_region_mae','purple_proxy_mae'):
            row[k+'_improvement_pct']=100*(base[k]-row[k])/max(base[k],1e-12)
    output={'samples':count,'ddim_steps':args.steps,'checkpoint_epoch':ck.get('epoch'),'diagnostics':diag,'scales':metrics}
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'metrics.json').write_text(json.dumps(output,indent=2))
    print(json.dumps(output,indent=2),flush=True)

if __name__=='__main__':main()
