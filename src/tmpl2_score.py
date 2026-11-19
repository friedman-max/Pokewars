"""tmpl2: template likelihood with the 3-tier generator finding (src/gen_model.py): coarse grid of tmpl_score extended
to +-90 deg (step 6), refinement by gen_fit.refine_x with relaxed priors (rotation flat to 90, shift ~9, blur up to 1.6,
shear ~0.15). tmpl_score's module globals are patched (same as out/gen/hyp2.py 'ang90'), so import this module, not
tmpl_score, in processes that use tmpl2."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import numpy as np, torch, torch.nn.functional as F
import tmpl_score as ts
from gen_fit import refine_x
torch.set_num_threads(int(os.environ.get('NT', '2')))

ts.ANG = np.arange(-90, 91, 6.0); ts.POSES = [(fl, a, s) for fl in (1.0, -1.0) for a in ts.ANG for s in ts.SC]
ts.TH44 = torch.tensor(np.array([np.c_[ts.fwd_inv(fl, a, s) * (ts.CAN / 32), np.zeros(2)] for fl, a, s in ts.POSES]), dtype=torch.float32)
ts.G44 = F.affine_grid(ts.TH44, (len(ts.POSES), 1, ts.CAN, ts.CAN), align_corners=False)
prep, coarse = ts.prep, ts.coarse
WIDE = dict(degmax=90, deghard=95, tmax=9, bmax=1.6, shw=0.15)


def refine(X, img_idx, S, masks, steps=100, prior=1.0, chunk=2048, **kw):
    o = dict(WIDE); o.update(kw)
    return refine_x(X, img_idx, S, masks, steps=steps, prior=prior, chunk=chunk, **o)
