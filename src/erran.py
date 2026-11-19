"""Error analysis of the held replica (tgap2 held --tags cnn1,cnn2a,cnn2b,cnn3a --as 1.0 --Ts 1.0).
  python erran.py cache   -> out/erran/cache.npz (pooled held/test posteriors, baseline held preds)
  python erran.py <exp>   see bottom.
Pseudo-truth for held images: out/pseudo3/v3_top.npz (full mode, uses held battle results -> analysis only)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, numpy as np, pandas as pd
from pipeline import P, held, held_names, rmse, test_pairs
from tgap_lib import predict_soft_x, lognorm

TAGS = ['cnn1', 'cnn2a', 'cnn2b', 'cnn3a']
OUT = P('out', 'erran'); os.makedirs(OUT, exist_ok=True)
CF = os.path.join(OUT, 'cache.npz')


def build_cache():
    from pool2 import load_sources, combine
    from tgap2 import load_params, mapped_test
    hs, hn = load_sources(TAGS, 'held'); ts, _ = load_sources(TAGS, 'test')
    prm = load_params(TAGS); tsm, done = mapped_test(TAGS, hs, ts, 'auto', 0.03); print('mapped', done)
    It, Lt = combine(tsm, 'loglin', prm); Ih, Lh = combine(hs, 'loglin', prm); tp, _ = test_pairs()
    np.savez(CF, Ih=Ih, Lh=Lh, It=It, Lt=Lt, tp=tp, hn=hn)


def load():
    z = np.load(CF, allow_pickle=True); d = {k: z[k] for k in z.files}
    d['M'] = np.load(P('out', 'mat2', 'fin_nh_ens_M.npy')).astype(np.float64)
    d['lu'] = np.load(P('out', 'mat2', 'pool2_held_cache.npz'))['lu']
    pl, y, rows = held(); d.update(pl=pl, y=y, rows=rows)
    ps = np.load(P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(ps['names'])}
    s = np.array([pos[n] for n in d['hn']]); d['tl'] = ps['label'][s].astype(np.int64); d['tc'] = ps['conf'][s]
    d['tok'] = d['tc'] > 0.99
    return d


def run(d, Ih=None, Lh=None, T=1.0, a_s=1.0, M=None):
    Ih = d['Ih'] if Ih is None else Ih; Lh = d['Lh'] if Lh is None else Lh
    return predict_soft_x(d['M'] if M is None else M, d['lu'], Ih, Lh, d['pl'], T, a_s, 8, extra=(d['It'], d['Lt'], d['tp']))


def fix(d, imgs, Ih=None, Lh=None):
    """Return (I, L) with images `imgs` replaced by a one-hot posterior on their pseudo-true class."""
    I = (d['Ih'] if Ih is None else Ih).copy(); L = (d['Lh'] if Lh is None else Lh).copy()
    I[imgs, 0] = d['tl'][imgs]; I[imgs, 1:] = (d['tl'][imgs, None] + np.arange(1, I.shape[1])[None]) % 1025
    L[imgs, 0] = 0.0; L[imgs, 1:] = -60.0
    return I, L


if __name__ == '__main__':
    if sys.argv[1] == 'cache': build_cache(); raise SystemExit
