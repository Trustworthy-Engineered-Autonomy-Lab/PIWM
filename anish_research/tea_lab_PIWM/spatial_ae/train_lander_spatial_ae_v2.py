#!/usr/bin/env python3
"""Spatial AE V2: frozen V1 encoder + explicit pose-controlled lander sprite.
Stage 1 trains a background decoder and a canonical sprite renderer with GT pose.
Does not overwrite V1 checkpoint. Pose mapping is learned from supervised data.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'spatial_ae'))
from train_lander_spatial_ae import SpatialLanderAE

BASE=Path('/blue/iruchkin/anish.mannem/spatial_comparison')
DATA=Path('/blue/iruchkin/aj.byreddy/tea_lab/data/lunar/lunar_train_intrinsic.npz')
CKPT=BASE/'frozen_baseline/spatial_ae_epoch20.pt'
SPLIT=BASE/'baseline_final_recovery_01/split_indices.npz'
OUT=BASE/'spatial_ae_v2_pose_v1'

class Lunar(Dataset):
    def __init__(self, data, indices):
        self.frames=data['frame'][indices]
        self.states=data['state'][indices][:,[0,1,2]].astype(np.float32)
    def __len__(self): return len(self.frames)
    def __getitem__(self,i):
        image=self.frames[i].astype(np.float32)
        if image.max()>1.0: image/=255.0
        return torch.from_numpy(image).permute(2,0,1),torch.from_numpy(self.states[i])

def purple_mask(img):
    # Conservative color segmentation; produces no false claim of perfect GT masks.
    r,g,b=img[:,0:1],img[:,1:2],img[:,2:3]
    return ((r>0.16)&(b>0.20)&(b>g*1.30)&(r>g*1.12)).float()

class PoseAEV2(nn.Module):
    def __init__(self, baseline):
        super().__init__()
        self.encoder=baseline.encoder
        self.appearance_head=baseline.appearance_head
        self.state_head=baseline.state_head
        for p in self.encoder.parameters(): p.requires_grad=False
        for p in self.appearance_head.parameters(): p.requires_grad=False
        for p in self.state_head.parameters(): p.requires_grad=False
        # Background decoder receives appearance only, never pose.
        self.background=nn.Sequential(
            nn.Conv2d(16,128,3,padding=1),nn.ReLU(),
            nn.ConvTranspose2d(128,64,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(16,3,4,2,1),nn.Sigmoid())
        # A canonical 24x24 RGBA sprite is generated from appearance.
        self.sprite=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
            nn.Linear(16,256),nn.ReLU(),nn.Linear(256,4*24*24))
        # Learn world-to-image translation; theta is explicitly rotated.
        self.xy_to_screen=nn.Linear(2,2)
        self.theta_bias=nn.Parameter(torch.zeros(()))
        self.theta_sign=nn.Parameter(torch.tensor(1.0))
        self.register_buffer('sprite_coords',torch.linspace(-1,1,24))

    def encode(self,image):
        with torch.no_grad():
            f=self.encoder(image)
            state=self.state_head(f.flatten(1))
            appearance=self.appearance_head(f)
        return state,appearance

    def decode(self,state,appearance,return_parts=False):
        n=state.shape[0]
        bg=self.background(appearance)
        sprite=self.sprite(appearance).reshape(n,4,24,24).sigmoid()
        # Grid sample output->sprite: translate and rotate a canonical sprite.
        xy=torch.tanh(self.xy_to_screen(state[:,:2]))
        theta=state[:,2]*self.theta_sign+self.theta_bias
        c,s=torch.cos(theta),torch.sin(theta)
        # Output coordinate normalized [-1,1], sprite occupies ~18 pixels wide
        # in 128x96 image. Scale 5.0 converts image coordinates to sprite coords.
        scale=5.0
        affine=torch.zeros(n,2,3,device=state.device,dtype=state.dtype)
        affine[:,0,0]=scale*c
        affine[:,0,1]=scale*s
        affine[:,1,0]=-scale*s
        affine[:,1,1]=scale*c
        affine[:,0,2]=-scale*(c*xy[:,0]+s*xy[:,1])
        affine[:,1,2]=scale*(s*xy[:,0]-c*xy[:,1])
        grid=F.affine_grid(affine,(n,4,96,128),align_corners=False)
        placed=F.grid_sample(sprite,grid,align_corners=False,padding_mode='zeros')
        alpha=placed[:,3:4]
        result=bg*(1-alpha)+placed[:,:3]*alpha
        if return_parts: return result,bg,alpha,xy
        return result

    def forward(self,image,ground_truth_state=None):
        pred,appearance=self.encode(image)
        pose=ground_truth_state if ground_truth_state is not None else pred
        return self.decode(pose,appearance,True),pred

def compute_loss(model, images, state, lander_weight):
    (pred,bg,alpha,xy),encoded_state=model(images,state)
    mask=purple_mask(images)
    # Lander weighting and direct sprite-mask alignment prevent tiny-object collapse.
    recon=((pred-images).abs()*(1+lander_weight*mask)).mean()
    mask_loss=F.binary_cross_entropy(alpha.clamp(1e-5,1-1e-5),mask)
    # Background should reconstruct non-lander pixels, not paint lander itself.
    bg_loss=((bg-images).abs()*(1-mask)).mean()
    loss=recon+0.3*mask_loss+0.5*bg_loss
    return loss,{'recon':recon.item(),'mask':mask_loss.item(),'background':bg_loss.item()}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--data',type=Path,default=DATA)
    ap.add_argument('--checkpoint',type=Path,default=CKPT)
    ap.add_argument('--split',type=Path,default=SPLIT)
    ap.add_argument('--out',type=Path,default=OUT)
    ap.add_argument('--epochs',type=int,default=20)
    ap.add_argument('--batch-size',type=int,default=64)
    ap.add_argument('--lr',type=float,default=3e-4)
    ap.add_argument('--lander-weight',type=float,default=15.)
    ap.add_argument('--workers',type=int,default=2)
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42);np.random.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    frozen=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if frozen.get('architecture')!='SpatialLanderAE':raise ValueError('Unexpected checkpoint architecture')
    channels=frozen['model_state_dict']['appearance_head.weight'].shape[0]
    if channels!=16:raise ValueError(f'V2 expects 16 appearance channels, got {channels}')
    baseline=SpatialLanderAE(channels)
    baseline.load_state_dict(frozen['model_state_dict'],strict=True)
    model=PoseAEV2(baseline).to(device)
    with np.load(args.data) as data, np.load(args.split) as splits:
        train=Lunar(data,splits['train']);val=Lunar(data,splits['val'])
    train_loader=DataLoader(train,batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True)
    val_loader=DataLoader(val,batch_size=args.batch_size,shuffle=False,num_workers=args.workers,pin_memory=True)
    optim=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=args.lr)
    history=[];best=float('inf')
    for epoch in range(1,args.epochs+1):
        stats={}
        for phase,loader in [('train',train_loader),('val',val_loader)]:
            model.train(phase=='train')
            total=0;count=0
            for image,state in loader:
                image=image.to(device,non_blocking=True);state=state.to(device,non_blocking=True)
                with torch.set_grad_enabled(phase=='train'):
                    loss,parts=compute_loss(model,image,state,args.lander_weight)
                    if phase=='train':
                        optim.zero_grad(set_to_none=True);loss.backward();optim.step()
                total+=loss.item()*len(image);count+=len(image)
            stats[phase]=total/count
        history.append({'epoch':epoch,**stats})
        print(f"Epoch {epoch:02d}/{args.epochs} train={stats['train']:.6f} val={stats['val']:.6f}",flush=True)
        if stats['val']<best:
            best=stats['val']
            torch.save({'architecture':'PoseAEV2','epoch':epoch,'model_state_dict':model.state_dict(),
                        'val_loss':best,'settings':vars(args)},args.out/'v2_best.pt')
        (args.out/'history.json').write_text(json.dumps(history,indent=2,default=str))
    print(f"Done. Best validation objective {best:.6f}. Checkpoint {args.out/'v2_best.pt'}",flush=True)
    print('IMPORTANT: training used ground-truth pose. Evaluate with predicted pose and theta interventions before claiming success.',flush=True)

if __name__=='__main__':main()
