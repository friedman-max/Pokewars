"""t18: pose distribution of the labeled wide-box truth fits (out/t18/labfit_<cfg>_*.npz): quantiles, histogram, mass beyond
the standard search box.  python -I t18_posedist.py [cfg]"""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
cfg = sys.argv[1] if len(sys.argv) > 1 else 'a2'
Z = [np.load(f) for f in sorted(glob.glob(P('out', 't18', f'labfit_{cfg}_[0-9].npz')))]
z = {k: np.concatenate([q[k] for q in Z]) for k in Z[0].files}; n = len(z['i']); print('labeled truth fits', n)
# canonical angle: flip folds rotation; report |ang| (degrees) and the signed angle
q = [0, 1, 5, 25, 50, 75, 95, 99, 100]
for k in ('ang', 'scale', 'blur', 'shear', 'aniso', 'tx', 'ty', 'erase', 'sig', 'eps'):
    v = z[k]; print(f'{k:6s}', np.percentile(v, q).round(3))
a = np.abs(z['ang']); print('|ang| hist (10 deg):', np.histogram(a, bins=np.arange(0, 190, 10))[0])
print('scale hist:', np.histogram(z['scale'], bins=np.r_[0.4, 0.55, 0.62, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.45, 1.6, 1.8, 2.2])[0])
print('blur hist:', np.histogram(z['blur'], bins=np.r_[0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.2, 3.1])[0])
print('|t| max hist:', np.histogram(np.maximum(np.abs(z['tx']), np.abs(z['ty'])), bins=np.r_[0, 2, 4, 6, 8, 9, 10, 11, 12, 14, 20])[0])
print('|shear| hist:', np.histogram(np.abs(z['shear']), bins=np.r_[0, 0.01, 0.03, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 2])[0])
out = dict(ang=(a > 95).mean(), ang90=(a > 90).mean(), sclo=(z['scale'] < 0.62).mean(), schi=(z['scale'] > 1.45).mean(),
           blhi=(z['blur'] > 1.6).mean(), bllo=(z['blur'] < 0.25).mean(), t=(np.maximum(np.abs(z['tx']), np.abs(z['ty'])) > 9).mean(),
           sh=(np.abs(z['shear']) > 0.3).mean())
print('fraction beyond the standard box:', {k: round(float(v), 4) for k, v in out.items()})
print('any beyond:', float(((a > 95) | (z['scale'] < 0.62) | (z['scale'] > 1.45) | (z['blur'] > 1.6) | (np.maximum(np.abs(z['tx']), np.abs(z['ty'])) > 9)).mean()))
