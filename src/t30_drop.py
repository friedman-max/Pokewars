"""t30: drop list for the matrix's pseudo rows: train.csv row indices of unlabeled battles whose pseudo pair (pseudo_cc and
pseudo_cc_noheld, conf filter as hyb5) is inconsistent: |result - labeled-only matrix| > THR, pa >= pb, labeled pair, or duplicated."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, N
thr = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
tr = pd.read_csv(P('data', 'train.csv')); lab = tr[tr.pokemon_id1.notna()]; u = tr[tr.pokemon_id1.isna()]; y = u.result.values
labk = set((lab.pokemon_id1.values.astype(int) - 1) * N + lab.pokemon_id2.values.astype(int) - 1)
ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64); drop = np.zeros(len(u), bool)
for f in ('pseudo_cc.npz', 'pseudo_cc_noheld.npz'):
    z = np.load(P('out', f), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
    ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
    pa, pb = z['label'][ia], z['label'][ib]; ok = np.minimum(z['conf'][ia], z['conf'][ib]) > 0.99; k = pa * N + pb
    _, inv, cnt = np.unique(k[ok], return_inverse=True, return_counts=True); dup = np.zeros(len(u), bool); dup[np.where(ok)[0]] = cnt[inv] > 1
    bad = ok & ((np.abs(y - ML[pa, pb]) > thr) | (pa >= pb) | np.isin(k, list(labk)) | dup)
    print(f, 'used', ok.sum(), 'flagged', bad.sum()); drop |= bad
np.save(P('out', 't30', f'pdrop_{thr:g}.npy'), u.index.values[drop]); print('drop rows', drop.sum())
