import numpy as np, glob, sys, torch
from lunar_discrete_v2 import LunarLanderDynamicsDiscrete

d = sys.argv[1]
files = sorted(glob.glob(d + '/*.npz'))
z = np.load(files[0])
print('keys:', z.files)
raw = z['lander_raw'].astype(np.float32)
act = z['action']
print('lander_raw', raw.shape, 'action', act.shape, act.dtype)
print('x range', raw[:,0].min(), raw[:,0].max(), '| theta range', raw[:,4].min(), raw[:,4].max())
if act.ndim > 1:
    print('WARNING: actions look continuous', act.shape, '-> phi expects discrete ints 0-3')
a = torch.as_tensor(np.asarray(act).reshape(len(raw), -1)[:,0])

phi = LunarLanderDynamicsDiscrete(learnable=False)
T = len(raw)
pred = phi(torch.from_numpy(raw[0:T-2]), torch.from_numpy(raw[1:T-1]), a[2:T].float()).numpy()
err = np.abs(pred - raw[2:T])
print('per-dim max abs error (x,y,x_dot,y_dot,theta,theta_dot):', np.round(err.max(0), 6))
print('mean abs error:', np.round(err.mean(), 8))