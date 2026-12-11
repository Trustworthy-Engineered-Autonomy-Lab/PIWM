#!/usr/bin/env python3
"""Read-only appearance sensitivity audit for PoseAE V2.3/V2.4."""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
# This script should be copied to PIWM/spatial_ae/ before execution.
sys.path.insert(0, str(Path.cwd() / 'spatial_ae'))
from evaluate_spatial_ae_v2_1 import load_models, batch_images
from train_lander_spatial_ae_v2_1 import CKPT, V2_CKPT, OUT as V21_OUT, DATA, SPLIT
from train_lander_spatial_ae_v2_3 import OUT as V23_OUT
from train_lander_spatial_ae_v2_4 import OUT as V24_OUT


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data', type=Path, default=DATA)
    p.add_argument('--split', type=Path, default=SPLIT)
    p.add_argument('--out', type=Path, default=Path('/blue/iruchkin/anish.mannem/spatial_comparison/appearance_sensitivity'))
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--max-samples', type=int, default=512)
    a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    base,_=load_models(device,CKPT,V2_CKPT,V21_OUT/'v2_1_best.pt')
    models={}
    for name,checkpoint,arch in [('V2.3',V23_OUT/'v2_3_best.pt','PoseAEV23'),('V2.4',V24_OUT/'v2_4_best.pt','PoseAEV24')]:
        model=copy.deepcopy(base['V2.1'])
        ck=torch.load(checkpoint,map_location='cpu',weights_only=False)
        if ck.get('architecture') != arch: raise ValueError(f'{checkpoint}: unexpected architecture {ck.get("architecture")}')
        model.load_state_dict(ck['model_state_dict'],strict=True)
        models[name]=model.to(device).eval()
    results={}
    with np.load(a.data,allow_pickle=False) as data, np.load(a.split,allow_pickle=False) as split, torch.inference_mode():
        ids=split['val']
        if a.max_samples>0: ids=ids[:a.max_samples]
        for name,model in models.items():
            sums={k:0.0 for k in ['baseline_mse','swap_full_mae','swap_bg_mae','swap_alpha_mae','swap_composite_minus_bg_mae','zero_full_mae','zero_bg_mae','zero_alpha_mae','zero_composite_minus_bg_mae']}
            count=0
            for start in range(0,len(ids),a.batch_size):
                images,states=batch_images(data,ids[start:start+a.batch_size],device)
                _,app=model.encode(images)
                normal,bg,alpha,_=model.decode(states,app,return_parts=True)
                # Roll appearance within the batch, with physical pose held fixed.
                swapped=app.roll(1,0) if len(app)>1 else -app
                altered=[('swap',swapped),('zero',torch.zeros_like(app))]
                sums['baseline_mse']+=((normal-images)**2).mean((1,2,3)).sum().item()
                for label,app_alt in altered:
                    new,new_bg,new_alpha,_=model.decode(states,app_alt,return_parts=True)
                    sums[f'{label}_full_mae']+=(new-normal).abs().mean((1,2,3)).sum().item()
                    sums[f'{label}_bg_mae']+=(new_bg-bg).abs().mean((1,2,3)).sum().item()
                    sums[f'{label}_alpha_mae']+=(new_alpha-alpha).abs().mean((1,2,3)).sum().item()
                    sums[f'{label}_composite_minus_bg_mae']+=((new-new_bg)-(normal-bg)).abs().mean((1,2,3)).sum().item()
                count+=len(images)
            results[name]={'samples':count,**{k:v/count for k,v in sums.items()}}
            print(name,json.dumps(results[name],indent=2),flush=True)
    (a.out/'metrics.json').write_text(json.dumps({'notes':'Swap keeps GT pose fixed; background is allowed to change but not retrained. Composite-minus-background changes do not imply sprite geometry changes.', 'models':results},indent=2))
    print('Saved',a.out/'metrics.json')

if __name__=='__main__':main()
