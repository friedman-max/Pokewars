"""t30: unl exclusion term with result-inconsistent pseudo battles removed (|result - labeled-only matrix at the v3 pair| > thr)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
import t30_eval as E
from softmask import base_mask, unl_rows, pair_post, accum_logw
env = E.C.held_env('tmpl20', E.DEF['Mh']); env.__class__ = E.Env2; y = env.y; base = base_mask()
p29 = np.load(P('out', 't30', 'p29_held.npy')); e29 = (p29 - y) ** 2
z = np.load(E.DEF['unl'], allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}; u = unl_rows(True)
a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2])
I = z['idx'][:, :8].astype(np.int64); q = z['prob'][:, :8].astype(np.float64); ia, ib = I[a], I[b]
Pr = pair_post(ia, q[a], ib, q[b], base); ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64)
res = np.abs(u.result.values - ML[ia[:, 0], ib[:, 0]])
for thr in (0.5, 1, 2, 3):
    keep = res <= thr
    for fl in (None, 4.0, 6.0):
        env.unl = accum_logw(ia[keep], ib[keep], Pr[keep]); env.ufloor = fl; env.M = E.get_M(E.DEF['Mh'])
        env.lbase = np.where(base, 0.0, -np.inf); env.base = base; env.sfloor = None
        e = (env.pred(env.excl(0.8, 0.8, 1.0, 8, 1.0)) - y) ** 2
        print(f'drop |res|>{thr} ({(~keep).sum()} battles) ufloor {fl}: held {E.C.hs(e)} vs tmpl29 {E.C.dss(e, e29)}', flush=True)
