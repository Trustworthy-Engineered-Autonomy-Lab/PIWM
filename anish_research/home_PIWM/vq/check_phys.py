"""
Quick physics self-consistency check (no GPU needed, runs on a login node against one shard).
Confirms that a shard's raw states + discrete actions reproduce phi_theta's next-state prediction.

    python check_phys.py /path/to/discrete_dataset_dir_or_shard.npz

If mean abs error is ~1e-5 or smaller, units and action alignment are correct.
Needs lunar_discrete_v2.py in the same directory.
"""
import numpy as np, glob, sys, torch
from lunar_discrete_v2 import LunarLanderDynamicsDiscrete

RAW_KEYS = ('lander_raw', 'raw_state', 'raw_states', 'state_raw', 'physics_state', 'raw')
ACT_KEYS = ('action', 'actions', 'act', 'acts', 'a', 'u')

d = sys.argv[1]
files = [d] if d.endswith('.npz') else sorted(glob.glob(d.rstrip('/') + '/*.npz'))
assert files, f'no npz found at {d}'
z = np.load(files[0])
print('shard:', files[0])
print('keys:', {k: z[k].shape for k in z.files})

rk = next((k for k in RAW_KEYS if k in z.files), None)
if rk is None:
    print(f'\nNo raw-state array (looked for {RAW_KEYS}). This shard has no raw Box2D states -- '
          'phi_theta cannot use it. Likely the normalized/continuous dataset.')
    sys.exit(1)
ak = next((k for k in ACT_KEYS if k in z.files), None)
raw = z[rk].astype(np.float32)[:, :6]
act = np.asarray(z[ak]).reshape(len(raw), -1)
print(f'\nraw state {rk!r} {raw.shape}   action {ak!r} {act.shape}')
print(f'x range [{raw[:,0].min():.3f}, {raw[:,0].max():.3f}]  '
      f'theta range [{raw[:,4].min():.3f}, {raw[:,4].max():.3f}]  '
      f'(raw Box2D: x ~ +/-10, theta in radians)')
if act.shape[1] > 1:
    print(f'WARNING: actions are {act.shape[1]}-D (continuous). phi_theta needs discrete ints 0..3.')
a = torch.as_tensor(act[:, 0].astype(np.float32))

phi = LunarLanderDynamicsDiscrete(learnable=False)
T = len(raw)
pred = phi(torch.from_numpy(raw[0:T-2]), torch.from_numpy(raw[1:T-1]), a[1:T-1]).numpy()
err = np.abs(pred - raw[2:T])
print('\nper-dim max abs error [x, y, x_dot, y_dot, theta, theta_dot]:')
print('  ', np.round(err.max(0), 6).tolist())
print(f'mean abs error: {err.mean():.3e}')
print('  -> units/actions OK' if err.mean() < 1e-3 else
      '  -> mismatch: wrong units, action misalignment, or theta != sim defaults')
