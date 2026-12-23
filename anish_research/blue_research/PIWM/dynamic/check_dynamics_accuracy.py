import sys
import torch
import numpy as np
import glob

sys.path.insert(0, '/blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic')
from lunar_discrete_v2 import LunarLanderDynamicsDiscrete

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load dynamics v2
dynamics = LunarLanderDynamicsDiscrete(learnable=False).to(device)
ckpt_dyn = torch.load('/blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic/checkpoints/dynamics_discrete_v2/best.pt',
                      map_location=device)
dynamics.load_state_dict(ckpt_dyn['model_state_dict'])
dynamics.eval()
print(f"Dynamics loaded! main_power={ckpt_dyn['main_engine_power']:.4f}")

# Load sample trajectories
test_dir = '/blue/iruchkin/aj.byreddy/tea_lab/PIWM/dynamic/data/lunar/lunar_discrete/train/shard_0029'
test_files = sorted(glob.glob(f"{test_dir}/*.npz"))[:10]

x_errors = []
y_errors = []

print(f"\n{'Frame':>5} | {'GT x':>8} | {'Pred x':>8} | {'x_err':>8} | {'GT y':>8} | {'Pred y':>8} | {'y_err':>8}")
print("-" * 65)

for traj_file in test_files[:3]:
    d = np.load(traj_file, allow_pickle=False)
    lander_raws = d['lander_raw']
    actions = d['action']

    for i in range(min(5, len(actions) - 1)):
        state_i   = torch.tensor(lander_raws[i],   dtype=torch.float32).unsqueeze(0).to(device)
        state_i1  = torch.tensor(lander_raws[i+1], dtype=torch.float32).unsqueeze(0).to(device)
        action_i1 = torch.tensor([actions[i+1]],   dtype=torch.long).to(device)

        with torch.no_grad():
            pred = dynamics(state_i, state_i1, action_i1)

        gt_x   = lander_raws[i+2][0]
        gt_y   = lander_raws[i+2][1]
        pred_x = pred[0, 0].item()
        pred_y = pred[0, 1].item()
        x_err  = abs(gt_x - pred_x)
        y_err  = abs(gt_y - pred_y)

        x_errors.append(x_err)
        y_errors.append(y_err)

        print(f"{i:>5} | {gt_x:>8.4f} | {pred_x:>8.4f} | {x_err:>8.4f} | {gt_y:>8.4f} | {pred_y:>8.4f} | {y_err:>8.4f}")

print(f"\nOverall:")
print(f"Mean x error: {np.mean(x_errors):.4f}")
print(f"Mean y error: {np.mean(y_errors):.4f}")
print(f"Mean x error (normalized): {np.mean(x_errors)*0.1:.4f}")
print(f"Mean y error (normalized): {np.mean(y_errors)*0.15:.4f}")
