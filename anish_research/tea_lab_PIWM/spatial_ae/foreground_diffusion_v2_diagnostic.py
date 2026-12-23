#!/usr/bin/env python3
"""Experimental frozen-V2.4 foreground residual DDPM. No baseline weights modified.
Train/eval on the existing train/val split; compare unmodified iteration 0 to diffusion.
"""
import argparse, copy, json, math, sys

# Compatibility for checkpoints serialized with newer pathlib internals.
import pathlib
import types

if 'pathlib._local' not in sys.modules:
    compat = types.ModuleType('pathlib._local')
    compat.Path = pathlib.Path
    compat.PosixPath = pathlib.PosixPath
    compat.WindowsPath = pathlib.WindowsPath
    compat.PurePath = pathlib.PurePath
    compat.PurePosixPath = pathlib.PurePosixPath
    compat.PureWindowsPath = pathlib.PureWindowsPath
    sys.modules['pathlib._local'] = compat

from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'spatial_ae'))
from train_lander_spatial_ae_v2_1 import create_model, purple_mask

BASE = Path('/blue/iruchkin/anish.mannem/spatial_comparison')
DATA = Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz')
SPLIT = BASE / 'baseline_final_recovery_01/split_indices.npz'
V23 = BASE / 'spatial_ae_v2_3/v2_3_best.pt'
V24 = BASE / 'spatial_ae_v2_4/v2_4_best.pt'
OUT = BASE / 'foreground_diffusion_v1'

class Frames(Dataset):
    def __init__(self, data, split, subset):
        with np.load(split) as s: ids = s[subset]
        with np.load(data) as d:
            self.frames = d['frame'][ids].copy()
            self.states = d['state'][ids, :3].astype(np.float32).copy()
    def __len__(self): return len(self.frames)
    def __getitem__(self, i):
        return torch.from_numpy(self.frames[i].copy()).permute(2,0,1).float()/255., torch.from_numpy(self.states[i].copy())

def load_spatial(device):
    model = create_model(device)
    ck = torch.load(V24, map_location='cpu', weights_only=False)
    assert ck.get('architecture') == 'PoseAEV24', ck.get('architecture')
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    return model

def extract(img, centers, size=32):
    # normalized centers; align_corners=False
    b,c,h,w=img.shape
    yy,xx=torch.meshgrid(torch.arange(size,device=img.device),torch.arange(size,device=img.device),indexing='ij')
    xpix=centers[:,0,None,None]*(w/2)+(w/2)-.5 + (xx-(size-1)/2)
    ypix=centers[:,1,None,None]*(h/2)+(h/2)-.5 + (yy-(size-1)/2)
    grid=torch.stack((2*(xpix+.5)/w-1,2*(ypix+.5)/h-1),-1)
    return F.grid_sample(img,grid,align_corners=False,padding_mode='border')

def paste_patch(patch, centers, h=96,w=128):
    # Reverse mapping from image coordinates to patch coordinates
    b=patch.shape[0]; size=patch.shape[-1]
    yy,xx=torch.meshgrid(torch.arange(h,device=patch.device),torch.arange(w,device=patch.device),indexing='ij')
    cx=(centers[:,0]+1)*w/2-.5
    cy=(centers[:,1]+1)*h/2-.5
    gx=2*(xx[None]-cx[:,None,None]+(size-1)/2+.5)/size-1
    gy=2*(yy[None]-cy[:,None,None]+(size-1)/2+.5)/size-1
    grid=torch.stack((gx,gy),-1)
    return F.grid_sample(patch,grid,align_corners=False,padding_mode='zeros')

class ResidualDenoiser(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.time = nn.Sequential(nn.Linear(4,64),nn.SiLU(),nn.Linear(64,64))
        self.c1=nn.Conv2d(7+64, width,3,padding=1)
        self.c2=nn.Conv2d(width,width,3,padding=1)
        self.c3=nn.Conv2d(width,width,3,padding=1)
        self.out=nn.Conv2d(width,3,3,padding=1)
    def forward(self,x,t,condition):
        t=t.float()/999.
        temb=torch.stack((t,torch.sin(t*2*math.pi),torch.cos(t*2*math.pi),t*t),1)
        e=self.time(temb)[:,:,None,None].expand(-1,-1,x.shape[2],x.shape[3])
        y=torch.cat((x,condition,e),1)
        y=F.silu(self.c1(y)); y=F.silu(self.c2(y)); y=F.silu(self.c3(y))
        return self.out(y)

def schedule(device):
    betas=torch.linspace(1e-4,.02,1000,device=device)
    return torch.cumprod(1-betas,0)

def prepare(spatial, images, states):
    with torch.no_grad():
        _,app=spatial.encode(images)
        baseline,bg,alpha,xy=spatial.decode(states,app,return_parts=True)
        # Crop is centered at pose-based location, independent of image target.
        base_patch=extract(baseline,xy)
        target_patch=extract(images,xy)
        mask_patch=extract(alpha,xy).clamp(0,1)
        # Foreground-only correction; model cannot change background pixels outside alpha.
        target_residual=((target_patch-base_patch)*mask_patch).clamp(-1,1)
        cond=torch.cat((base_patch,mask_patch),1)
    return baseline,alpha,xy,cond,target_residual

@torch.no_grad()
def sample(net,cond,alpha_bars,steps=40,seed=123):
    # Deterministic DDIM eta=0, correctly using previous *sampled* timestep.
    gen=torch.Generator(device=cond.device).manual_seed(seed)
    x=torch.randn((cond.shape[0],3,32,32),generator=gen,device=cond.device)
    ts=torch.linspace(999,0,steps,device=cond.device).long().unique_consecutive()
    for i,t in enumerate(ts):
        tval=int(t.item())
        tvec=torch.full((len(x),),tval,device=x.device,dtype=torch.long)
        a=alpha_bars[tval]
        eps=net(x,tvec,cond)
        x0=(x-(1-a).sqrt()*eps)/a.sqrt()
        if i+1==len(ts): x=x0
        else:
            prev=int(ts[i+1].item()); ap=alpha_bars[prev]
            x=ap.sqrt()*x0+(1-ap).sqrt()*eps
    return x

def evaluate(net,spatial,loader,ab,device,steps,max_batches,out):
    net.eval(); sums={}; count=0; samples=[]
    for idx,(images,states) in enumerate(loader):
        if max_batches and idx>=max_batches: break
        images=images.to(device); states=states.to(device)
        baseline,alpha,xy,cond,_=prepare(spatial,images,states)
        residual=sample(net,cond,ab,steps,seed=123+idx)
        # Alpha-gated residual. Spatial background network and sprite parameters unchanged.
        gate=cond[:,3:4]
        correction=paste_patch(residual*gate,xy)
        refined=(baseline+correction).clamp(0,1)
        proxy=purple_mask(images)
        for label,pred in [('baseline',baseline),('diffusion',refined)]:
            vals={
                'full_mse':((pred-images)**2).mean((1,2,3)),
                'alpha_region_mae':((pred-images).abs()*alpha).sum((1,2,3))/(3*alpha.sum((1,2,3)).clamp_min(1)),
                'purple_proxy_mae':((pred-images).abs()*proxy).sum((1,2,3))/(3*proxy.sum((1,2,3)).clamp_min(1)),
            }
            for name,v in vals.items(): sums.setdefault(f'{label}_{name}',[]).extend(v.cpu().tolist())
        outside=((refined-baseline).abs()*(1-alpha)).mean((1,2,3))
        sums.setdefault('outside_alpha_change_mae',[]).extend(outside.cpu().tolist())
        if len(samples)<8:
            for j in range(min(len(images),8-len(samples))):
                samples.append(torch.stack((images[j],baseline[j],refined[j])).cpu())
        count+=len(images)
    metrics={'samples':count,'ddim_steps':steps,'metrics':{k:float(np.mean(v)) for k,v in sums.items()}}
    for metric in ('full_mse','alpha_region_mae','purple_proxy_mae'):
        a=metrics['metrics'][f'baseline_{metric}'];b=metrics['metrics'][f'diffusion_{metric}']
        metrics['metrics'][f'{metric}_relative_improvement_pct']=100*(a-b)/max(a,1e-12)
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    if samples:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig,axs=plt.subplots(len(samples),3,figsize=(9,2.4*len(samples)),squeeze=False)
        for i,triplet in enumerate(samples):
            for j in range(3):
                axs[i,j].imshow(triplet[j].permute(1,2,0).clamp(0,1).numpy());axs[i,j].axis('off')
                if i==0:axs[i,j].set_title(('Original','Iteration 0','Diffusion')[j])
        fig.tight_layout();fig.savefig(out/'comparison.png',dpi=130);plt.close(fig)
    print(json.dumps(metrics,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['train','eval'])
    p.add_argument('--data',type=Path,default=DATA)
    p.add_argument('--split',type=Path,default=SPLIT)
    p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--epochs',type=int,default=15)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--max-batches',type=int,default=0)
    p.add_argument('--steps',type=int,default=40)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    torch.manual_seed(42);np.random.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if device.type!='cuda': raise RuntimeError('GPU required; submit through Slurm')
    spatial=load_spatial(device)
    net=ResidualDenoiser().to(device)
    ab=schedule(device)
    args.out.mkdir(parents=True,exist_ok=True)
    if args.mode=='train':
        loader=DataLoader(Frames(args.data,args.split,'train'),batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True)
        optimizer=torch.optim.AdamW(net.parameters(),lr=2e-4)
        for epoch in range(1,args.epochs+1):
            net.train(); total=0.;n=0
            for idx,(images,states) in enumerate(loader):
                if args.max_batches and idx>=args.max_batches:break
                images=images.to(device,non_blocking=True);states=states.to(device,non_blocking=True)
                _,_,_,cond,x0=prepare(spatial,images,states)
                t=torch.randint(0,1000,(len(x0),),device=device)
                eps=torch.randn_like(x0);a=ab[t,None,None,None]
                xt=a.sqrt()*x0+(1-a).sqrt()*eps
                pred=net(xt,t,cond)
                loss=F.mse_loss(pred,eps)
                optimizer.zero_grad(set_to_none=True);loss.backward();optimizer.step()
                total+=loss.item()*len(images);n+=len(images)
            print(f'epoch={epoch} train_noise_mse={total/max(n,1):.6f} samples={n}',flush=True)
            torch.save({'model_state_dict':net.state_dict(),'epoch':epoch,'architecture':'ResidualDenoiserV1'},args.out/'last.pt')
        print('Training complete:',args.out/'last.pt',flush=True)
    else:
        ck=torch.load(BASE/'foreground_diffusion_v1/last.pt',map_location='cpu',weights_only=False)
        assert ck.get('architecture')=='ResidualDenoiserV1'
        net.load_state_dict(ck['model_state_dict'],strict=True)
        loader=DataLoader(Frames(args.data,args.split,'val'),batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True)
        with torch.inference_mode():evaluate(net,spatial,loader,ab,device,args.steps,args.max_batches,args.out/'evaluation')

if __name__=='__main__':main()
