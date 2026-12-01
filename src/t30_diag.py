"""t30 diag: pseudo-labeled unlabeled battles used by the matchup matrix (hyb5: pseudo_cc hard labels, min conf > 0.99).
Constraint violations, residuals vs the labeled-only sim (tf_nsF_M) and vs the production matrices, agreement with v3."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, N, held
tr = pd.read_csv(P('data', 'train.csv'))
lab = tr[tr.pokemon_id1.notna()]; la, lb, ly = lab.pokemon_id1.values.astype(int) - 1, lab.pokemon_id2.values.astype(int) - 1, lab.result.values
u = tr[tr.pokemon_id1.isna()]; hr = set(held()[2]); ish = np.array([i in hr for i in u.index])
cc = np.load(P('out', 'pseudo_cc.npz'), allow_pickle=True); v3 = np.load(P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True)
pos = {n: i for i, n in enumerate(cc['names'])}; ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
c = np.minimum(cc['conf'][ia], cc['conf'][ib]); ok = c > 0.99
pa, pb, y = cc['label'][ia], cc['label'][ib], u.result.values
va, vb = v3['label'][ia], v3['label'][ib]; vc = np.minimum(v3['conf'][ia], v3['conf'][ib])
labset = set(zip(la, lb))
print('unl rows', len(u), 'held', ish.sum(), 'used (cc min conf > .99)', ok.sum(), 'used non-held', (ok & ~ish).sum())
inv = pa >= pb; dupl = np.array([(x, z) in labset for x, z in zip(pa, pb)])
key = pa * N + pb; _, inv_i, cnt = np.unique(key[ok], return_inverse=True, return_counts=True); dupu = np.zeros(len(u), bool); dupu[np.where(ok)[0]] = cnt[inv_i] > 1
agree = (pa == va) & (pb == vb)
for nm, m in (('order pa>=pb', inv), ('labeled dup', dupl), ('dup among used unl', dupu), ('cc != v3 pair', ~agree)):
    print(f'{nm:22s}: all {m.sum():6d}  used {(m & ok).sum():6d}')
mats = {'sim tf_nsF': np.load(P('out', 't23', 'tf_nsF_M.npy')), 'all_h10': np.load(P('out', 't25', 'all_h10_M.npy')),
        'nh_h10': np.load(P('out', 't25', 'nh_h10_M.npy'))}
for nm, M in mats.items():
    M = M.astype(np.float64); rl = ly - M[la, lb]; ru = y - M[pa, pb]
    q = lambda r: ' '.join(f'{v:.2f}' for v in np.quantile(np.abs(r), [.5, .9, .99, .999]))
    print(f'{nm:10s} |res| q50/90/99/99.9 labeled {q(rl)} | used unl {q(ru[ok])} | used nonheld {q(ru[ok & ~ish])} | rmse lab {np.sqrt((rl**2).mean()):.3f} unl {np.sqrt((ru[ok]**2).mean()):.3f}')
    for t in (1, 2, 3, 5):
        print(f'   |res|>{t}: labeled {(np.abs(rl) > t).mean()*100:.3f}%  used unl {(np.abs(ru[ok]) > t).mean()*100:.3f}% (n {(np.abs(ru[ok]) > t).sum()}), '
              f'of those cc!=v3 {(~agree[ok & (np.abs(ru) > t)]).mean()*100:.1f}%, order-viol {inv[ok & (np.abs(ru) > t)].sum()}, v3 conf<.99 {(vc[ok & (np.abs(ru) > t)] < .99).mean()*100:.1f}%')
