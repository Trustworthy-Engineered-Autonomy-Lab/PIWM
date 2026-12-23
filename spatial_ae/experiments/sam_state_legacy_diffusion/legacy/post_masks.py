"""SAM inference, generic mask geometry, coordinate calibration and shape losses."""
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.stats import skew
import torch
import torch.nn.functional as F
from spatial_diffusion_data import file_hash

PROMPT='purple spacecraft with landing legs'
HEIGHT,WIDTH=96,128


def mask_info(mask):
    y,x=np.where(mask)
    n=len(x)
    clipped=bool(n and (x.min()==0 or x.max()==WIDTH-1 or y.min()==0 or y.max()==HEIGHT-1))
    return dict(pixels=n,found=n>=20,valid=n>=20 and not clipped,clipped=clipped,
                cx=float(x.mean()) if n else None,cy=float(y.mean()) if n else None)


def mask_pose(mask):
    """Existing directed-heading convention; evaluation only, not a loss heuristic.

    Segmentation is supplied by SAM. The inherited narrow-axis/skew rule can be
    ambiguous for symmetric objects; it is retained to compare existing theta.
    """
    meta=mask_info(mask)
    if not meta['found']:return None
    y,x=np.where(mask);cx,cy=x.mean(),y.mean()
    points=np.stack((x-cx,-(y-cy)),1).astype(np.float64)
    eig,vec=np.linalg.eigh(np.cov(points.T));axis=vec[:,eig.argmin()]
    projection=points@axis;s=skew(projection)
    if abs(s)>=.15:head=axis if s>0 else -axis
    else:
        pos,neg=projection>0,projection<0
        py=(y-cy)[pos].mean() if pos.any() else 0
        ny=(y-cy)[neg].mean() if neg.any() else 0
        head=-axis if py>ny else axis
    theta=np.arctan2(head[1],head[0])-np.pi/2
    return np.array([2*cx/127-1,1-2*cy/95,np.arctan2(np.sin(theta),np.cos(theta))])


def angular_error(a,b):
    return float(abs(np.arctan2(np.sin(a-b),np.cos(a-b))))


def fit_calibration(physical_xy,encoded_xy,sam_xy,min_samples=100):
    """Train-only affine world->AE image centroid. States do not retrain the AE.

    Targets are the frozen encoder's mask centroids, matching its decoder input.
    Actual SAM detections filter usable frames and independently check agreement.
    """
    physical_xy=np.asarray(physical_xy,dtype=np.float64)
    encoded_xy=np.asarray(encoded_xy,dtype=np.float64)
    sam_xy=np.asarray(sam_xy,dtype=np.float64)
    if len(physical_xy)<min_samples:raise ValueError('Too few training-only calibration frames.')
    design=np.column_stack((physical_xy,np.ones(len(physical_xy))))
    if np.linalg.matrix_rank(design)!=3:raise ValueError('Training calibration needs variation in both x and y.')
    keep=np.ones(len(design),bool);pixel_scale=np.array([127/2,95/2])
    for _ in range(3):
        coef=np.linalg.lstsq(design[keep],encoded_xy[keep],rcond=None)[0]
        residual=np.linalg.norm((design@coef-encoded_xy)*pixel_scale,axis=1)
        keep=residual<=np.quantile(residual,.95)
    coef=np.linalg.lstsq(design[keep],encoded_xy[keep],rcond=None)[0]
    if np.linalg.cond(coef[:2])>100:raise ValueError('World/image calibration is nearly singular.')
    return dict(coefficients=coef.tolist(),inverse=np.linalg.inv(coef[:2]).tolist(),
        train_frames=len(design),retained_train_frames=int(keep.sum()),
        fitting_split='train only',target='frozen AE mask-derived centroid, filtered by actual SAM',
        train_error_pixels=np.abs((design@coef-encoded_xy)*pixel_scale).mean(0).tolist(),
        encoder_vs_sam_mae_pixels=np.abs((encoded_xy-sam_xy)*pixel_scale).mean(0).tolist())


def mapped_pose(physical,calibration):
    if isinstance(physical,torch.Tensor):
        c=physical.new_tensor(calibration['coefficients'])
        xy=physical[...,:2]@c[:2]+c[2]
        return torch.cat((xy,torch.atan2(physical[...,2:3].sin(),physical[...,2:3].cos())),-1)
    p=np.array(physical,dtype=np.float64,copy=True);c=np.asarray(calibration['coefficients'])
    p[...,:2]=p[...,:2]@c[:2]+c[2];p[...,2]=np.arctan2(np.sin(p[...,2]),np.cos(p[...,2]))
    return p.astype(np.float32)


def physical_xy(image_xy,calibration):
    if isinstance(image_xy,torch.Tensor):
        c=image_xy.new_tensor(calibration['coefficients']);inv=image_xy.new_tensor(calibration['inverse'])
        return (image_xy-c[2])@inv
    c=np.asarray(calibration['coefficients'])
    return (np.asarray(image_xy)-c[2])@np.asarray(calibration['inverse'])


def stats(mask):
    y,x=torch.meshgrid(torch.arange(HEIGHT,device=mask.device,dtype=mask.dtype),
                       torch.arange(WIDTH,device=mask.device,dtype=mask.dtype),indexing='ij')
    mass=mask.sum((-2,-1)).clamp_min(1e-8)
    cx=(mask*x).sum((-2,-1))/mass;cy=(mask*y).sum((-2,-1))/mass
    dx=x-cx[:,None,None];dy=y-cy[:,None,None]
    xx=(mask*dx.square()).sum((-2,-1))/mass;yy=(mask*dy.square()).sum((-2,-1))/mass
    xy=(mask*dx*dy).sum((-2,-1))/mass
    q=torch.stack((xx-yy,2*xy),-1)
    q=q/(q.square().sum(-1,keepdim=True)+1e-6).sqrt()
    center=torch.stack((2*cx/127-1,1-2*cy/95),-1)
    return center,q


def shape_terms(mask,target):
    # Generic silhouette terms; the foreground class comes entirely from SAM.
    area=target.sum((-2,-1)).clamp_min(1)
    dice=1-(2*(mask*target).sum((-2,-1))+1)/(mask.sum((-2,-1))+area+1)
    missing=(target*(1-mask)).sum((-2,-1))/area
    excess=((1-target)*mask).sum((-2,-1))/area
    edge=torch.zeros_like(dice)
    for dim in (-2,-1):
        pd,td=torch.diff(mask,dim=dim),torch.diff(target,dim=dim)
        edge+=(pd-td).abs().sum((-2,-1))/(td.abs().sum((-2,-1))+1)
    return dice,missing,excess,edge


@torch.no_grad()
def warp_source(source_mask,source_theta,requested_image_pose,device):
    """Source-only rigid shape hypothesis. Never reads the future image or mask."""
    meta=mask_info(source_mask)
    if not meta['valid']:return None,dict(meta,enabled=False,reason='missing_or_clipped_source')
    tensor=torch.tensor(source_mask[None],device=device,dtype=torch.float32)
    p=requested_image_pose[0];cx=(p[0]+1)*127/2;cy=(1-p[1])*95/2
    delta=p[2]-float(source_theta);c,s=delta.cos(),delta.sin()
    y,x=torch.meshgrid(torch.arange(HEIGHT,device=device,dtype=tensor.dtype),
                       torch.arange(WIDTH,device=device,dtype=tensor.dtype),indexing='ij')
    dx,dy=x-cx,y-cy
    sx=c*dx-s*dy+meta['cx'];sy=s*dx+c*dy+meta['cy']
    grid=torch.stack((2*(sx+.5)/WIDTH-1,2*(sy+.5)/HEIGHT-1),-1)[None]
    target=F.grid_sample(tensor[:,None],grid,align_corners=False)[:,0]
    retained=float(target.sum())/meta['pixels']
    if float(target.sum())<20 or retained<.8:
        return None,dict(meta,enabled=False,reason='target_clipped',retained=retained)
    return target.detach(),dict(meta,enabled=True,reason='valid',retained=retained)


class SAM:
    """Actual frozen SAM 3 for cached targets, candidate selection and evaluation.

    Only this class imports foundation SAM. Input conversion/thresholding is
    deliberately outside autograd; differentiable guidance uses ae.soft_mask.
    """
    def __init__(self,checkpoint,prompt=PROMPT,confidence=.2,cache=None,device='cuda'):
        print('[stage] Loading frozen SAM 3 once; prompt: '+prompt,flush=True)
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
        self.prompt,self.confidence,self.device=prompt,confidence,device
        self.checkpoint_sha256=file_hash(checkpoint)
        self.model=build_sam3_image_model(checkpoint_path=str(checkpoint),load_from_HF=False,
                                         device=device,eval_mode=True).eval().requires_grad_(False)
        self.processor=Sam3Processor(self.model,device=device,confidence_threshold=confidence)
        print('[stage] SAM 3 loaded; object confidence='+str(confidence)+'; pixel threshold=0.5',flush=True)
        self.signature=dict(checkpoint_sha256=self.checkpoint_sha256,prompt=prompt,
                            object_confidence=confidence,pixel_threshold=.5,
                            candidate='highest-scoring nonempty mask',rounding='round to uint8')
        self.cache=Path(cache) if cache else None
        if self.cache:self.cache.mkdir(parents=True,exist_ok=True)

    @torch.inference_mode()
    def predict(self,rgb):
        if isinstance(rgb,torch.Tensor):rgb=rgb.detach().cpu().permute(1,2,0).numpy()
        rgb=np.asarray(rgb)
        if rgb.shape!=(HEIGHT,WIDTH,3) or not np.isfinite(rgb).all():raise ValueError('Invalid SAM RGB input.')
        if rgb.dtype!=np.uint8:
            if rgb.min()<0 or rgb.max()>1:raise ValueError('Expected RGB in [0,1].')
            rgb=np.rint(rgb*255).astype(np.uint8)
        key=hashlib.sha256(json.dumps(self.signature,sort_keys=True).encode()+rgb.tobytes()).hexdigest()
        path=self.cache/(key+'.npz') if self.cache else None
        if path and path.exists():
            with np.load(path,allow_pickle=False) as a:
                mask=a['mask'];meta=json.loads(str(a['metadata'].item()))
            if mask.shape!=(HEIGHT,WIDTH) or mask.dtype!=np.bool_:raise ValueError('Invalid SAM cache mask.')
            return mask,meta
        context=torch.autocast('cuda',dtype=torch.bfloat16) if str(self.device).startswith('cuda') else nullcontext()
        with context:
            state=self.processor.set_image(Image.fromarray(rgb))
            output=self.processor.set_text_prompt(state=state,prompt=self.prompt)
            scores=output['scores'].detach().float().cpu().numpy().reshape(-1)
            probabilities=output['masks_logits'].detach().float().cpu().numpy().reshape(len(scores),HEIGHT,WIDTH)
            hard=output['masks'].detach().cpu().numpy().reshape(len(scores),HEIGHT,WIDTH)
        if not np.isfinite(probabilities).all() or not np.isfinite(scores).all():raise ValueError('Nonfinite SAM result.')
        if probabilities.size and (probabilities.min()<0 or probabilities.max()>1):raise ValueError('Unexpected SAM probability API.')
        if not np.array_equal(hard,probabilities>.5):raise ValueError('SAM probability/hard-mask API changed.')
        ids=np.flatnonzero(hard.reshape(len(scores),HEIGHT*WIDTH).any(1))
        chosen=int(ids[np.argmax(scores[ids])]) if len(ids) else -1
        mask=hard[chosen].astype(bool) if chosen>=0 else np.zeros((HEIGHT,WIDTH),bool)
        meta=dict(candidate=chosen,candidates=len(scores),score=float(scores[chosen]) if chosen>=0 else None)
        if path:
            temporary=path.with_suffix('.partial.npz')
            np.savez_compressed(temporary,mask=mask,metadata=json.dumps(meta));temporary.replace(path)
        return mask,meta
