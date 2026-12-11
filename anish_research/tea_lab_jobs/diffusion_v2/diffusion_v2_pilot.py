#!/usr/bin/env python3
"""V3.1 foreground-conditioned DDPM pilot. Separate output; no existing checkpoints modified."""
import argparse, json, math, random
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

BASE=Path('/blue/iruchkin/anish.mannem/spatial_comparison/diffusion_v2_foregrounds')
OUT=Path('/blue/iruchkin/anish.mannem/spatial_comparison/diffusion_v2_pilot')

class Sprites(Dataset):
    def __init__(self, split):
        with np.load(BASE/f'{split}_filtered.npz') as d:
            rgb=d['sprites'].astype('float32')/255.
            a=d['masks'].astype('float32')/255.
            theta=d['states'][:,2].astype('float32')
        self.x=torch.from_numpy(np.concatenate([rgb*a[...,None],a[...,None]],-1)).permute(0,3,1,2).contiguous()*2-1
        self.theta=torch.from_numpy(theta)
    def __len__(self): return len(self.theta)
    def __getitem__(self,i): return self.x[i],self.theta[i]

class Block(nn.Module):
    def __init__(self,ci,co,emb):
        super().__init__()
        self.c1=nn.Conv2d(ci,co,3,padding=1)
        self.c2=nn.Conv2d(co,co,3,padding=1)
        self.e=nn.Linear(emb,co)
        self.skip=nn.Conv2d(ci,co,1) if ci!=co else nn.Identity()
        self.n1=nn.GroupNorm(8,co)
        self.n2=nn.GroupNorm(8,co)
    def forward(self,x,e):
        h=F.silu(self.n1(self.c1(x))+self.e(e)[:,:,None,None])
        return (self.n2(self.c2(h))+self.skip(x))/math.sqrt(2)

class Denoiser(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.emb=nn.Sequential(nn.Linear(5,128),nn.SiLU(),nn.Linear(128,128))
        self.stem=nn.Conv2d(4,width,3,padding=1)
        self.b1=Block(width,width,128)
        self.down1=nn.Conv2d(width,width*2,4,2,1)
        self.b2=Block(width*2,width*2,128)
        self.down2=nn.Conv2d(width*2,width*3,4,2,1)
        self.mid=Block(width*3,width*3,128)
        self.up2=nn.ConvTranspose2d(width*3,width*2,4,2,1)
        self.b3=Block(width*4,width*2,128)
        self.up1=nn.ConvTranspose2d(width*2,width,4,2,1)
        self.b4=Block(width*2,width,128)
        self.out=nn.Sequential(nn.GroupNorm(8,width),nn.SiLU(),nn.Conv2d(width,4,3,padding=1))
    def forward(self,x,t,theta):
        t=t.float()/199.
        features=torch.stack((t,torch.sin(2*math.pi*t),torch.cos(2*math.pi*t),torch.sin(theta),torch.cos(theta)),1)
        e=self.emb(features)
        a=self.b1(self.stem(x),e)
        b=self.b2(self.down1(a),e)
        m=self.mid(self.down2(b),e)
        h=self.b3(torch.cat((self.up2(m),b),1),e)
        h=self.b4(torch.cat((self.up1(h),a),1),e)
        return self.out(h)

def schedule(device):
    # Cosine alpha-bar schedule, 200 steps, terminal alpha-bar > 0.
    n=200
    z=torch.linspace(0,n,n+1,device=device)/n
    abar=torch.cos(((z+0.008)/1.008)*math.pi/2).square()
    abar=abar/abar[0]
    betas=(1-abar[1:]/abar[:-1]).clamp(0.0001,0.999)
    return torch.cumprod(1-betas,dim=0)

@torch.no_grad()
def sample(net,ab,theta,seed=42,steps=50):
    device=theta.device
    g=torch.Generator(device=device).manual_seed(seed)
    x=torch.randn((len(theta),4,48,48),device=device,generator=g)
    ts=torch.linspace(len(ab)-1,0,steps,device=device).long().unique_consecutive()
    for i,t in enumerate(ts):
        ti=int(t.item()); a=ab[ti]
        eps=net(x,torch.full((len(theta),),ti,device=device,dtype=torch.long),theta)
        x0=(x-(1-a).sqrt()*eps)/a.sqrt()
        if i+1==len(ts): x=x0
        else:
            ap=ab[int(ts[i+1].item())]
            x=ap.sqrt()*x0+(1-ap).sqrt()*eps
    return x.clamp(-1,1)

def preview(net,ab,device,epoch,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    angles=torch.tensor([-1.,-.5,0.,.5,1.,-1.,-.5,0.,.5,1.],device=device)
    net.eval()
    z=sample(net,ab,angles)
    z=(z.cpu().permute(0,2,3,1).numpy()+1)/2
    fig,axs=plt.subplots(2,5,figsize=(12,5))
    for i,ax in enumerate(axs.flat):
        a=z[i,:,:,3:4]
        rgb=np.clip(z[i,:,:,:3],0,1)
        ax.imshow(rgb*a,interpolation='nearest')
        ax.set_title(f'theta={angles[i].item():+.2f}')
        ax.axis('off')
    fig.tight_layout();fig.savefig(out/f'preview_epoch_{epoch:03d}.png',dpi=160);plt.close(fig)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--epochs',type=int,default=5)
    p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if not torch.cuda.is_available(): raise RuntimeError('CUDA GPU required')
    torch.manual_seed(42);np.random.seed(42);random.seed(42)
    args.out.mkdir(parents=True,exist_ok=True)
    device=torch.device('cuda')
    train=DataLoader(Sprites('train'),batch_size=args.batch_size,shuffle=True,num_workers=2,pin_memory=True)
    val=DataLoader(Sprites('val'),batch_size=args.batch_size,shuffle=False,num_workers=2,pin_memory=True)
    net=Denoiser().to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=2e-4)
    ab=schedule(device)
    history=[]
    for epoch in range(1,args.epochs+1):
        scores={}
        for split,loader in [('train',train),('val',val)]:
            net.train(split=='train');total=0.;count=0
            for x,theta in loader:
                x=x.to(device,non_blocking=True);theta=theta.to(device,non_blocking=True)
                t=torch.randint(len(ab),(len(x),),device=device)
                noise=torch.randn_like(x)
                a=ab[t,None,None,None]
                xt=a.sqrt()*x+(1-a).sqrt()*noise
                with torch.set_grad_enabled(split=='train'):
                    pred=net(xt,t,theta)
                    loss=F.mse_loss(pred,noise)
                    if split=='train':
                        opt.zero_grad(set_to_none=True);loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
                        opt.step()
                total+=loss.item()*len(x);count+=len(x)
            scores[split]=total/count
        history.append({'epoch':epoch,**scores})
        print(json.dumps(history[-1]),flush=True)
        torch.save({'model_state_dict':net.state_dict(),'epoch':epoch,'architecture':'DenoiserV2Pilot','history':history},args.out/'last.pt')
        (args.out/'history.json').write_text(json.dumps(history,indent=2))
        if epoch==args.epochs or epoch==1:preview(net,ab,device,epoch,args.out)
    print('Finished:',args.out,flush=True)

if __name__=='__main__':main()
