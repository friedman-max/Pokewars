"""t30: calibration proxy of the v3 pseudo pair beliefs: per joint-confidence bin, share of unlabeled battles whose v3 top pair
is inconsistent with the result under the labeled-only matrix (|res| > 1), vs the expected error 1 - conf."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
tr = pd.read_csv(P('data', 'train.csv')); u = tr[tr.pokemon_id1.isna()]; y = u.result.values
ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64)
for f in ('pseudo3/v3_top.npz', 'pseudo3/v3_noheld_top.npz', 't30/ps/a_noheld.npz'):
    z = np.load(P('out', *f.split('/')), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
    ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
    pj = z['conf'][ia].astype(np.float64) * z['conf'][ib]; bad = np.abs(y - ML[z['label'][ia], z['label'][ib]]) > 1
    print(f)
    edges = [0, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 1.000001]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (pj >= lo) & (pj < hi)
        if m.sum(): print(f'   joint conf [{lo}, {hi}): n {m.sum():6d}  expected err {np.mean(1 - pj[m]):.5f}  inconsistent |res|>1 {bad[m].mean():.5f} ({bad[m].sum()})')
