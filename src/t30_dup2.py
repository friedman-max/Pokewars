"""t30: duplicates between unlabeled-train battles and LABELED pairs, using mask-free identities (CNN prior top-1, no BP/mask)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, N, held
tr = pd.read_csv(P('data', 'train.csv'))
lab = tr[tr.pokemon_id1.notna()]; u = tr[tr.pokemon_id1.isna()]; y = u.result.values
names = pd.read_csv(P('probs', 'cnn1_unl_names.csv')).iloc[:, 0].values; pos = {n: i for i, n in enumerate(names)}
z = np.load(P('out', 'pseudo3', 'prior_cnn1_cnn2a_cnn2b.npz')); L = z['L'] - z['L'].max(1, keepdims=True); p = np.exp(L); p /= p.sum(1, keepdims=True)
ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
pa, pb = z['I'][ia, 0].astype(int), z['I'][ib, 0].astype(int); c = np.minimum(p[ia, 0], p[ib, 0])
ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64); r = np.abs(y - ML[pa, pb])
lk = (lab.pokemon_id1.values.astype(int) - 1) * N + lab.pokemon_id2.values.astype(int) - 1; ly = dict(zip(lk, lab.result.values))
k = pa * N + pb
for thr in (0.9, 0.99, 0.999):
    ok = c > thr; inlab = ok & np.isin(k, lk)
    agree = np.array([abs(y[q] - ly[k[q]]) < 0.4 for q in np.where(inlab)[0]])
    print(f'prior conf>{thr}: rows {ok.sum()}, pa<pb {(pa[ok] < pb[ok]).mean():.4f}, pair is labeled: {inlab.sum()} (with-replacement expect ~{ok.sum() * len(lk) / (N * (N - 1) / 2):.0f}); '
          f'result agrees with labeled result (|d|<0.4): {agree.sum()}; |res vs ML|<0.5 among all ok {(r[ok] < 0.5).mean():.4f}')
    for q in np.where(inlab)[0][:12]:
        print(f'    y {y[q]:.2f} lab y {ly[k[q]]:.2f} ML {ML[pa[q], pb[q]]:.2f} conf {p[ia[q], 0]:.4f}/{p[ib[q], 0]:.4f}')
# unl-unl dups with prior labels (no BP): rate and agreement
for thr in (0.99, 0.999):
    ok = (c > thr) & (pa < pb); idx = np.where(ok)[0]; vals, inv, cnt = np.unique(k[ok], return_inverse=True, return_counts=True)
    d = np.where(cnt[inv] > 1)[0]; agr = []
    for v in vals[cnt > 1]:
        m = idx[k[idx] == v]; agr.append(np.ptp(y[m]) < 0.4)
    print(f'unl-unl prior conf>{thr} (pa<pb): rows {ok.sum()}, dup pairs {(cnt > 1).sum()}, result-consistent {np.sum(agr)}; with-replacement expect ~{ok.sum()**2 / (N * (N - 1)):.0f} pairs')
