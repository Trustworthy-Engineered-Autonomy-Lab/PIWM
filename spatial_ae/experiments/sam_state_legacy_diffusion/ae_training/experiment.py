#!/usr/bin/env python3
"""Fresh matched control versus segmentation replacing the state-training loss."""
import argparse
import faulthandler
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
from PIL import Image,ImageDraw
import torch
import common as h
from segmentation_pose import SegmentationPoseSpatialAE,objective,predict,save_model,load_model
from metrics import evaluate
import constraint_checker as checker

ARMS=('state_control','seg_pose')
SHARED=('encoder','appearance_head','decode_input','decoder')


def shared_hash(model):
    import hashlib
    digest=hashlib.sha256()
    for name in SHARED:
        for key,value in getattr(model,name).state_dict().items():
            digest.update((name+'.'+key).encode());digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_data(args):
    folder=Path(args.cache);settings=json.loads((folder/'settings.json').read_text())
    complete=json.loads((folder/'complete.json').read_text())
    if complete['settings_sha256']!=h.sha(folder/'settings.json'):raise ValueError('Changed cache settings.')
    hashes=dict(data_sha256=h.sha(args.data),split_sha256=h.sha(args.split),cache_settings_sha256=h.sha(folder/'settings.json'))
    if any(settings.get(k)!=hashes[k] for k in ('data_sha256','split_sha256')):raise ValueError('Data/split differ from SAM cache.')
    if settings.get('prompt')!='purple spacecraft with landing legs' or settings.get('confidence')!=.2:
        raise ValueError('Use the existing matched SAM cache (prompt and object confidence 0.2).')
    images,states=h.load_archive(args.data);train,val=h.load_split(args.split,len(images))
    arrays={k:np.load(folder/(k+'.npy'),allow_pickle=False) for k in ('masks','found','processed')}
    if arrays['masks'].shape!=(len(images),96,128) or arrays['masks'].dtype!=np.bool_:
        raise ValueError('Invalid source SAM masks.')
    if any(arrays[k].shape!=(len(images),) or arrays[k].dtype!=np.bool_ for k in ('found','processed')) or not arrays['processed'].all():
        raise ValueError('Incomplete SAM cache.')
    return images,states,train,val,arrays,hashes


def run_arm(args,arm,data):
    images,states,train,val,cache,hashes=data
    h.base.seed_all(args.seed)
    model=(h.base.SpatialLanderAE(16) if arm=='state_control' else SegmentationPoseSpatialAE(16,args.pose_power)).to(args.device)
    optimizer=torch.optim.Adam(model.parameters(),lr=args.lr)
    dataset=h.FrameData(images,states,cache['masks'],cache['found'],provider='sam')
    training=h.loader(dataset,train,args,True);validation=h.loader(dataset,val,args)
    meta={int(i):dict(h.base.mask_metadata(h.base.hard_mask(h.rgb_array(images[i])),32,.65,20),
        source_detectable=checker.extract_theta(h.rgb_array(images[i])) is not None) for i in val}
    root=Path(args.out)/arm;root.mkdir()
    cfg=dict(vars(args),**hashes,arm=arm,appearance_channels=16,initial_shared_sha256=shared_hash(model),
        initialization='random; identical initial encoder/appearance/RGB-decoder parameters for both arms',
        state_weight=1. if arm=='state_control' else 0.,segmentation_weight=0. if arm=='state_control' else args.seg_weight,
        global_weight=1.,lambda_chroma=4.,sam_rgb_weight=1.,crop_size=32,min_pixels=20,
        segmentation_validity='Same cached-mask eligibility as SAM RGB crop; missing/ineligible masks skip segmentation, not RGB/chroma',
        pose_representation='simulator_xytheta' if arm=='state_control' else 'normalized image centroid x right/y up and mask-derived theta',
        state_labels_used_for_training_loss=arm=='state_control',state_labels_used_for_validation_selection=True,
        selection='Original eligible validation RGB theta; IoU breaks ties. No test selection.',
        encoder_frozen=False,decoder_frozen=False,student_used=False,diffusion_compatible=False,
        reconstruction_decoder_input='Predicted pose and appearance grid; no target pose supplied',
        geometry='P(foreground)^pose_power weighted moments; narrow axis and inherited skew/head-tail convention',
        script_sha256=h.sha(__file__),model_sha256=h.sha(Path(__file__).with_name('segmentation_pose.py')),
        helper_sha256=h.sha(h.__file__),base_sha256=h.sha(h.base.__file__),checker_sha256=h.sha(checker.__file__))
    h.json_write(root/'settings.json',cfg);np.savez(root/'split_indices.npz',train=train,validation=val)
    history=[];best=key_best=None;probe=None
    for epoch in range(args.epochs+1):
        sums={k:0. for k in ('total','rgb_bce','chroma','sam_rgb','state','segmentation')};count=active=0
        if epoch:
            model.train()
            for cpu in training:
                # Removing the key makes accidental simulator-state use in this arm an error.
                if arm=='seg_pose':cpu={k:v for k,v in cpu.items() if k!='state'}
                batch=h.base.to_device(cpu,args.device)
                rgb,latent,logits=predict(model,batch['image'])
                terms=objective(rgb,latent,logits,batch,arm,args.seg_weight)
                if arm=='seg_pose' and probe is None and batch['valid'].any():
                    g=torch.autograd.grad(terms['segmentation'].mean(),logits,retain_graph=True)[0]
                    if not torch.isfinite(g).all() or not g.abs().sum()>0:raise RuntimeError('Missing segmentation gradient.')
                    probe=dict(epoch=epoch,mask_gradient_rms=float(g.square().mean().sqrt()),training_state_key_present='state' in batch)
                    h.json_write(root/'gradient_check.json',probe)
                loss=terms['total'].mean()
                if not torch.isfinite(loss):raise RuntimeError('Nonfinite training loss.')
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True);optimizer.step()
                for k in sums:sums[k]+=float(terms[k].detach().sum())
                count+=len(rgb);active+=int(batch['valid'].sum())
        metrics,rows=evaluate(model,dataset,validation,args.device,meta)
        entry=dict(epoch=epoch,validation=metrics,train_terms={k:v/count if count else None for k,v in sums.items()},
            train_frames=count,active_mask_supervision_frames=active)
        history.append(entry);h.json_write(root/'history.json',history)
        if epoch==0:save_model(root/'initial.pt',model,optimizer,epoch,metrics,cfg)
        else:
            m=metrics['eligible'];key=(m['theta_rate'],m['mean_iou'])
            if key_best is None or key>key_best:
                best=entry;key_best=key;save_model(root/'best.pt',model,optimizer,epoch,metrics,cfg)
                h.csv_write(root/'best_validation_frames.csv',rows)
            save_model(root/'last.pt',model,optimizer,epoch,metrics,cfg)
            h.csv_write(root/'last_validation_frames.csv',rows)
        m=metrics['eligible']
        print(f'{arm} epoch {epoch}/{args.epochs}: RGB theta={m["theta_pass"]}/{m["frames"]} ({100*m["theta_rate"]:.2f}%); latent theta={100*m["latent_theta_rate"]:.2f}%; IoU={m["mean_iou"]:.4f}; state loss={entry["train_terms"]["state"]}; seg loss={entry["train_terms"]["segmentation"]}',flush=True)
    if arm=='seg_pose' and probe is None:raise ValueError('No valid SAM segmentation supervision.')
    h.json_write(root/'summary.json',dict(arm=arm,best=best,last=history[-1],initial_shared_sha256=cfg['initial_shared_sha256'],
        state_labels_used_for_training_loss=arm=='state_control',state_labels_used_for_validation_selection=True,selection_uses_test=False))


def panels(args,data,tables):
    images,_,_,val,cache,_=data
    control=tables['state_control'];new=tables['seg_pose'];selected=[]
    rng=np.random.default_rng(args.seed)
    for near in (False,True):
        pool=[int(i) for i in val if control[int(i)]['valid'] and control[int(i)]['near']==near]
        if pool:selected+=rng.choice(pool,min(6,len(pool)),replace=False).tolist()
    def passed(r):return r['theta_error'] is not None and r['theta_error']<=.3
    for a,b in ((True,False),(False,True)):
        ids=[int(i) for i in val if control[int(i)]['valid'] and passed(control[int(i)])==a and passed(new[int(i)])==b]
        selected+=ids[:8]
    models={arm:load_model(Path(args.out)/arm/'best.pt',args.device)[0].eval() for arm in ARMS}
    for folder in ('previews','zooms'):(Path(args.out)/folder).mkdir()
    with torch.inference_mode():
        for i in dict.fromkeys(selected):
            rgb=h.rgb_array(images[i]);tensor=torch.from_numpy(rgb).permute(2,0,1)[None].to(args.device)
            entries=[('Original RGB',rgb)]
            for arm in ARMS:
                pred,_,logits=predict(models[arm],tensor);err=tables[arm][i]['theta_error']
                label=arm+'; RGB theta '+(f'{np.degrees(err):.1f} deg' if err is not None else 'missing')
                entries.append((label,pred[0].permute(1,2,0).cpu().numpy()))
                if logits is not None:learned=(logits[0,0].sigmoid()>.5).cpu().numpy()
            for label,mask in [('Cached SAM target',cache['masks'][i]),('Encoder mask head',learned)]:
                entries.append((label,np.repeat(mask[...,None],3,2).astype(np.float32)))
            ys,xs=np.where(h.base.hard_mask(rgb));x0=int(np.clip(round(xs.mean())-16,0,96));y0=int(np.clip(round(ys.mean())-16,0,64))
            for folder,zoom in (('previews',False),('zooms',True)):
                width,height=(224,224) if zoom else (320,240)
                canvas=Image.new('RGB',(5*width,height+55),'white');draw=ImageDraw.Draw(canvas)
                draw.text((5,3),f'Validation frame {i}; fixed source cohort; third RGB column = segmentation replacement',fill='black')
                for col,(label,pixels) in enumerate(entries):
                    draw.text((col*width+3,22),label,fill='black')
                    tile=Image.fromarray(np.rint(np.clip(pixels,0,1)*255).astype(np.uint8))
                    if zoom:tile=tile.crop((x0,y0,x0+32,y0+32))
                    canvas.paste(tile.resize((width,height),Image.Resampling.NEAREST),(col*width,50))
                canvas.save(Path(args.out)/folder/f'frame_{i}.png')


def compare(args,data):
    summaries={a:json.loads((Path(args.out)/a/'summary.json').read_text()) for a in ARMS}
    if len({s['initial_shared_sha256'] for s in summaries.values()})!=1:raise AssertionError('Shared initial weights differ.')
    rows=[];tables={}
    for arm in ARMS:
        tables[arm]={}
        for r in __import__('csv').DictReader((Path(args.out)/arm/'best_validation_frames.csv').open()):
            i=int(r['index']);r['valid']=r['valid']=='True';r['near']=r['near']=='True'
            r['theta_error']=float(r['theta_error']) if r['theta_error'] else None;tables[arm][i]=r
        for phase in ('best','last'):
            entry=summaries[arm][phase]
            for group,metrics in entry['validation'].items():rows.append(dict(arm=arm,phase=phase,epoch=entry['epoch'],group=group,**metrics))
    if tables[ARMS[0]].keys()!=tables[ARMS[1]].keys():raise AssertionError('Frame IDs differ.')
    for i,r in tables[ARMS[0]].items():
        if any(r[k]!=tables[ARMS[1]][i][k] for k in ('valid','near')):raise AssertionError('Cohorts differ.')
    h.csv_write(Path(args.out)/'comparison.csv',rows)
    h.json_write(Path(args.out)/'comparison.json',dict(arms=summaries,
        note='Fresh architecture-plus-supervision comparison. seg_pose training loss does not use simulator labels; validation metrics and best-checkpoint selection do. Its x/y pose is image coordinates, not simulator state.'))
    panels(args,data,tables)


def bundle(folder):
    root=Path(folder);target=root/'sam_seg_pose_results.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(root.rglob('*')):
            if path.is_file() and path.suffix in ('.json','.csv','.png','.npz','.npy'):archive.write(path,path.relative_to(root))
    print(f'Download reports/images: {target}',flush=True)
    return target


def run(args):
    faulthandler.enable(all_threads=True)
    if args.device.startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Submit the Slurm GPU job.')
    if Path(args.out).exists():raise FileExistsError('Use a new output directory.')
    data=load_data(args);Path(args.out).mkdir(parents=True)
    h.json_write(Path(args.out)/'experiment.json',dict(vars(args),**data[-1],arms=list(ARMS),
        new_training_uses_state_labels=False,validation_and_selection_use_state_labels=True,
        source_sam_prompt='purple spacecraft with landing legs',source_sam_object_confidence=.2,source_sam_pixel_threshold=.5))
    for arm in ARMS:run_arm(args,arm,data)
    compare(args,data)
    h.json_write(Path(args.out)/'training_complete.json',dict(completed=True,epochs=args.epochs,arms=list(ARMS)))
    bundle(args.out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','split','cache','out'):p.add_argument('--'+key,required=True)
    p.add_argument('--epochs',type=int,default=80);p.add_argument('--batch-size',type=int,default=32)
    p.add_argument('--workers',type=int,default=4);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=1e-4);p.add_argument('--seg-weight',type=float,default=1.)
    p.add_argument('--pose-power',type=float,default=4.);p.add_argument('--device',default='cuda')
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.workers<0 or not all(np.isfinite(x) and x>0 for x in (args.lr,args.seg_weight,args.pose_power)):
        p.error('Invalid training parameters.')
    run(args)


if __name__=='__main__':main()
