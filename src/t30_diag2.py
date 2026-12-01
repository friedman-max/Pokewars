"""t30 diag2: out-of-sample residuals of the pseudo-labeled unlabeled battles vs the labeled-only hyb5 matrix
(out/t30/cpu/lab_h5_s*_M.npy, mean). Also: best alternative pair within the v3 top-8 x top-8 given the result."""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, N, held
from softmask import base_mask
tr = pd.read_csv(P('data', 'train.csv'))
u = tr[tr.pokemon_id1.isna()]; hr = set(held()[2]); ish = np.array([i in hr for i in u.index]); y = u.result.values
fs = sorted(glob.glob(P('out', 't30', 'cpu', 'lab_h5_s*_M.npy'))); ML = np.mean([np.load(f).astype(np.float64) for f in fs], 0)
print('lab-only matrices', [os.path.basename(f) for f in fs])
if len(fs) > 1:
    a0, a1 = np.load(fs[0]), np.load(fs[1]); print('seed-to-seed rms over all pairs %.3f' % np.sqrt(((a0 - a1) ** 2).mean()))
base = base_mask()
for nm in ('pseudo_cc', 'v3'):
    z = np.load(P('out', 'pseudo_cc.npz') if nm == 'pseudo_cc' else P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True)
    pos = {n: i for i, n in enumerate(z['names'])}; ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
    pa, pb = z['label'][ia], z['label'][ib]; c = np.minimum(z['conf'][ia], z['conf'][ib]); ok = c > 0.99
    r = y - ML[pa, pb]; ar = np.abs(r)
    print(f'{nm}: used {ok.sum()} |res| q50/90/99/99.9 ' + ' '.join(f'{v:.2f}' for v in np.quantile(ar[ok], [.5, .9, .99, .999])))
    for t in (0.5, 0.75, 1, 1.5, 2, 3, 5):
        print(f'   |res|>{t}: used {(ar[ok] > t).sum():5d} ({(ar[ok] > t).mean()*100:.3f}%)  non-held {(ar[ok & ~ish] > t).sum():5d}  not-used {(ar[~ok] > t).sum()} of {(~ok).sum()}')
    np.save(P('out', 't30', f'res_{nm}.npy'), r)
# v3 top-8 alternative given the result (lab-only M)
z = np.load(P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
I = z['idx'][:, :8].astype(np.int64); i1, i2 = I[ia], I[ib]
R = np.abs(y[:, None, None] - ML[i1[:, :, None], i2[:, None, :]]) + np.where(base[i1[:, :, None], i2[:, None, :]], 0, 99)
best = R.reshape(len(y), -1).argmin(1); r0 = R[:, 0, 0]; rb = R.reshape(len(y), -1).min(1)
for t in (1, 2, 3):
    m = r0 > t
    print(f'v3 top pair |res|>{t} (incl. invalid=99): {m.sum()}; an alternative in top-8x8 fits within 0.5: {(rb[m] < 0.5).sum()}, rank of alt (a,b) median {np.median(best[m] // 8) if m.any() else -1}/{np.median(best[m] % 8) if m.any() else -1}')
