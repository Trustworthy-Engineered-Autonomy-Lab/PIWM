"""Exact inference architecture of the selected segmentation-pose AE.
The inherited heading convention is preserved for checkpoint compatibility.
"""
import torch
from torch import nn
import torch.nn.functional as F

class SpatialLanderAE(nn.Module):
    """Spatial appearance plus supervised pose; NOT guaranteed disentangled.

    No image skip connections: decoder sees only the stored latent.
    The packed vector format is a serialization convenience, not an FC bottleneck.
    """
    def __init__(self, appearance_channels=16):
        super().__init__()
        self.appearance_channels = appearance_channels
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1), nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1), nn.ReLU())
        self.appearance_head = nn.Conv2d(256, appearance_channels, 1)
        self.state_head = nn.Linear(256 * 6 * 8, 3)
        self.decode_input = nn.Sequential(
            nn.Conv2d(appearance_channels + 3, 256, 3, padding=1), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid())

    def encode(self, image):
        features = self.encoder(image)
        return self.state_head(features.flatten(1)), self.appearance_head(features)

    def encode_latent(self, image):
        state, appearance = self.encode(image)
        return torch.cat((state, appearance.flatten(1)), dim=1)

    def decode(self, latent):
        expected = 3 + self.appearance_channels * 6 * 8
        if latent.ndim != 2 or latent.shape[1] != expected:
            raise ValueError(f'Expected packed spatial latent (B,{expected}), got {latent.shape}')
        state = latent[:, :3, None, None].expand(-1, -1, 6, 8)
        appearance = latent[:, 3:].reshape(-1, self.appearance_channels, 6, 8)
        return self.decoder(self.decode_input(torch.cat((appearance, state), dim=1)))

    def forward(self, image):
        latent = self.encode_latent(image)
        return self.decode(latent), latent

class _SafeAtan2(torch.autograd.Function):
    """Exact atan2 forward; bound its singular backward near an undefined axis."""
    @staticmethod
    def forward(ctx,y,x):
        ctx.save_for_backward(y,x)
        return torch.atan2(y,x)
    @staticmethod
    def backward(ctx,grad):
        y,x=ctx.saved_tensors
        denominator=(x.square()+y.square()).clamp_min(1e-8)
        return grad*x/denominator,-grad*y/denominator

def moments_pose(weights):
    """Weighted pixel geometry; heading-sign decisions are piecewise constant.

    Moments/centroids and the axis angle pass gradients. The head/tail decision
    uses the inherited skew/fallback rule and has no derivative across its flip.
    Equal scaling of dx/dy preserves angles for non-square 96x128 images.
    """
    if weights.ndim!=3:raise ValueError('Expected B,H,W weights.')
    batch,height,width=weights.shape
    w=weights/weights.sum((-2,-1),keepdim=True).clamp_min(torch.finfo(weights.dtype).tiny)
    yy,xx=torch.meshgrid(torch.arange(height,device=w.device,dtype=w.dtype),
                        torch.arange(width,device=w.device,dtype=w.dtype),indexing='ij')
    cx=(w*xx).sum((-2,-1));cy=(w*yy).sum((-2,-1))
    scale=float(max(height,width))
    dx=(xx-cx[:,None,None])/scale
    dy=-(yy-cy[:,None,None])/scale
    cxx=(w*dx.square()).sum((-2,-1));cyy=(w*dy.square()).sum((-2,-1));cxy=(w*dx*dy).sum((-2,-1))
    axis=.5*_SafeAtan2.apply(2*cxy,cxx-cyy)
    ux,uy=-axis.sin(),axis.cos()
    projection=dx*ux[:,None,None]+dy*uy[:,None,None]
    variance=(w*projection.square()).sum((-2,-1))
    skew=(w*projection.pow(3)).sum((-2,-1))/(variance+1e-12).pow(1.5)
    pos=(projection>0).to(w.dtype);neg=(projection<0).to(w.dtype)
    py=(w*pos*(-dy)).sum((-2,-1))/(w*pos).sum((-2,-1)).clamp_min(1e-12)
    ny=(w*neg*(-dy)).sum((-2,-1))/(w*neg).sum((-2,-1)).clamp_min(1e-12)
    fallback=torch.where(py>ny,-torch.ones_like(py),torch.ones_like(py))
    sign=torch.where(skew.abs()>=.15,torch.where(skew>0,1.,-1.),fallback)
    theta=_SafeAtan2.apply(sign*uy,sign*ux)-torch.pi/2
    theta=torch.atan2(theta.sin(),theta.cos())
    pose=torch.stack((2*cx/(width-1)-1,1-2*cy/(height-1),theta),1)
    anisotropy=((cxx-cyy).square()+4*cxy.square()).sqrt()/(cxx+cyy).clamp_min(1e-12)
    return pose,dict(cx=cx,cy=cy,skew=skew,anisotropy=anisotropy)

def logits_pose(logits,power=4.):
    # Normalize P(foreground)^power without underflow; suppress diffuse background.
    weights=F.softmax(power*F.logsigmoid(logits[:,0]).flatten(1),dim=1).reshape_as(logits[:,0])
    return moments_pose(weights)

class SegmentationPoseSpatialAE(nn.Module):
    def __init__(self,appearance_channels=16,pose_power=4.):
        super().__init__()
        reference=SpatialLanderAE(appearance_channels)
        for name in ('encoder','appearance_head','decode_input','decoder'):
            setattr(self,name,getattr(reference,name))
        self.appearance_channels=appearance_channels;self.pose_power=float(pose_power)
        self.mask_head=nn.Sequential(
            nn.ConvTranspose2d(256,64,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(64,32,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(32,16,4,2,1),nn.ReLU(),
            nn.ConvTranspose2d(16,1,4,2,1))

    def encode_with_mask(self,image):
        feature=self.encoder(image)
        logits=self.mask_head(feature)
        pose,_=logits_pose(logits,self.pose_power)
        appearance=self.appearance_head(feature)
        return torch.cat((pose,appearance.flatten(1)),1),logits

    def encode_latent(self,image):return self.encode_with_mask(image)[0]

    def decode(self,latent):
        expected=3+self.appearance_channels*6*8
        if latent.ndim!=2 or latent.shape[1]!=expected:raise ValueError('Invalid packed mask-pose latent.')
        pose=latent[:,:3,None,None].expand(-1,-1,6,8)
        appearance=latent[:,3:].reshape(-1,self.appearance_channels,6,8)
        return self.decoder(self.decode_input(torch.cat((appearance,pose),1)))

    def forward_with_mask(self,image):
        latent,logits=self.encode_with_mask(image)
        return self.decode(latent),latent,logits

    def forward(self,image):
        rgb,latent,_=self.forward_with_mask(image)
        return rgb,latent

