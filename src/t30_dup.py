"""t30: are pair duplicates real? Confident v3 pseudo pairs (unl, all 79200) and labeled pairs: duplicate counts and result agreement."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, N, held
tr = pd.read_csv(P('data', 'train.csv'))
lab = tr[tr.pokemon_id1.notna()]; u = tr[tr.pokemon_id1.isna()]; hr = set(held()[2]); ish = np.array([i in hr for i in u.index])
z = np.load(P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
pa, pb = z['label'][ia], z['label'][ib]; c = np.minimum(z['conf'][ia], z['conf'][ib]); y = u.result.values
ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64); r = np.abs(y - ML[pa, pb])
print('lab rows', len(lab), 'unique ordered', len(set(zip(lab.pokemon_id1, lab.pokemon_id2))), 'unique unordered', len(set(map(lambda t: (min(t), max(t)), zip(lab.pokemon_id1, lab.pokemon_id2)))))
for thr in (0.99, 0.9999):
    ok = (c > thr) & (r < 0.5)        # confident and consistent with the labeled-only matrix
    k = pa[ok] * N + pb[ok]; ku = np.minimum(pa[ok], pb[ok]) * N + np.maximum(pa[ok], pb[ok])
    vals, inv, cnt = np.unique(k, return_inverse=True, return_counts=True)
    d = cnt[inv] > 1; idx = np.where(ok)[0]
    print(f'conf>{thr} & |res|<0.5: rows {ok.sum()}, dup rows (ordered) {d.sum()} in {(cnt > 1).sum()} pairs; unordered dups {len(ku) - len(np.unique(ku))}; '
          f'held among dup rows {ish[idx[d]].sum()}; expected with replacement ~{ok.sum()**2 / (2 * N * (N - 1) / 2):.0f}')
    # result agreement within dup groups
    yy = y[idx]; diffs = []
    for v in vals[cnt > 1]:
        m = k == v; diffs.append(np.ptp(yy[m]))
    diffs = np.array(diffs); print('   within-dup |y diff|: q50 %.3f q90 %.3f max %.3f, n %d' % (np.median(diffs), np.quantile(diffs, .9), diffs.max(), len(diffs)) if len(diffs) else '')
    # random-pair baseline: |y diff| between two random confident rows with |res|<0.5 at pairs having same M bucket is not needed; use binomial noise ~0.15
    order_rev = (pa[ok] > pb[ok]).sum(); print('   pa>pb among them', order_rev)
# labeled pairs vs unl confident pseudo pairs
labk = set((lab.pokemon_id1.values.astype(int) - 1) * N + lab.pokemon_id2.values.astype(int) - 1)
ok = (c > 0.9999) & (r < 0.5); kk = pa * N + pb; m = ok & np.isin(kk, list(labk))
print('confident consistent unl rows whose pair is a labeled pair:', m.sum())
lk = (lab.pokemon_id1.values.astype(int) - 1) * N + lab.pokemon_id2.values.astype(int) - 1; ly = dict(zip(lk, lab.result.values))
for q in np.where(m)[0][:20]: print(f'   unl y {y[q]:.2f} lab y {ly[kk[q]]:.2f} M {ML[pa[q], pb[q]]:.2f} held {ish[q]}')
print('--- dup pair details (conf>0.99, |res|<0.5)')
ok = (c > 0.99) & (r < 0.5); k = pa * N + pb; idx = np.where(ok)[0]
vals, cnt = np.unique(k[ok], return_counts=True)
im1, im2 = u.noisy_image1.values, u.noisy_image2.values
for v in vals[cnt > 1]:
    rr = idx[k[idx] == v]
    print(f'pair ({v // N},{v % N}) M {ML[v // N, v % N]:.2f}: ' + ' | '.join(f'row {u.index[q]} y {y[q]:.3f} held {ish[q]} imgs {im1[q][-12:-4]},{im2[q][-12:-4]} conf {z["conf"][ia[q]]:.5f}/{z["conf"][ib[q]]:.5f}' for q in rr))
