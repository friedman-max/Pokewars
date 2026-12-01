"""t28 shared helpers: tmpl26 held evaluation (tmpl20-style posteriors + out/t25/nh_h10_M.npy, alpha_s 0.8)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
from t13_erran import load, run

A_S = 0.8


def base(ptag='tmpl20'):
    d = load(['tmpl12']); zh = np.load(P('probs', f'{ptag}_unl_top32.npz')); zt = np.load(P('probs', f'{ptag}_test_top32.npz'))
    d.update(Ih=zh['idx'].astype(np.int64), Lh=zh['logp'].astype(np.float64), It=zt['idx'].astype(np.int64), Lt=zt['logp'].astype(np.float64))
    d['M'] = np.load(P('out', 't25', 'nh_h10_M.npy')).astype(np.float64)
    return d


def score(d, Ih=None, Lh=None, It=None, Lt=None):
    dd = d if It is None else dict(d, It=It, Lt=Lt)
    p = run(dd, Ih, Lh, a_s=A_S); return (p - d['y']) ** 2


def fmt(e, ref=None):
    s = f'held {np.sqrt(e.mean()):.4f} ({np.sqrt(e[0::2].mean()):.4f}/{np.sqrt(e[1::2].mean()):.4f})'
    if ref is not None:
        de = e - ref; s += f' dSSE {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f})'
    return s


# ---- tmpl29 environment (t29_comb held_env, tmpl20 posteriors, ufloor 4, a_h a_x 0.8) ----
_E29 = {}


def env29():
    if 'e' not in _E29:
        from t29_comb import held_env
        e = held_env('tmpl20', P('out', 't25', 'nh_h10_M.npy')); e.ufloor = 4.0; _E29['e'] = e
        _E29['ex'] = (e.I.copy(), e.L.copy(), e.extra)
    return _E29['e']


def score29(Ih=None, Lh=None, It=None, Lt=None):
    e = env29(); I0, L0, X0 = _E29['ex']
    e.I = I0 if Ih is None else Ih; e.L = L0 if Lh is None else Lh
    e.extra = X0 if It is None else (It, Lt, X0[2])
    p = e.pred(e.excl(0.8, 0.8, 1.0, 8, 1.0), 1.0); e.I, e.L, e.extra = I0, L0, X0
    return (p - e.y) ** 2
