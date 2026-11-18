"""Held eval of the soft pair-exclusion pipeline vs the hard-mask baseline (same pooling inputs as evaluate_held2.py cnn2a).
Needs out/softmask/pseudo_cc_noheld_top.npz (python softpseudo.py --out ../out/softmask/pseudo_cc_noheld_top.npz --exclude_held 1).
Usage: python softmask_held.py [--wc 0.85 --T 0.65 --a_s 2 --T_s 1.5 --ks 8 --k 8 --au 1]"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import argparse, numpy as np, pandas as pd
from pipeline import *
from softmask import *
ap = argparse.ArgumentParser()
for k_, d in dict(wc=0.85, T=0.65, a_s=2.0, T_s=1.5, au=1.0, floor=0.0).items(): ap.add_argument('--' + k_, type=float, default=d)
ap.add_argument('--ks', type=int, default=8); ap.add_argument('--k', type=int, default=8); ap.add_argument('--tag', default='cnn2a')
g = ap.parse_args()
M = np.load(P('out', 'hyb', 'fnh_ens_M.npy')).astype(np.float64); pl, y, rows = held()
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
hn = held_names(); UI, UL = load_topk(P('probs', f'{g.tag}_unl_top32.npz'))
un = pd.read_csv(P('probs', f'{g.tag}_unl_names.csv')).iloc[:, 0].values
pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in hn]); HI, HL = UI[sel], UL[sel]
rng = np.random.default_rng(0); A = rng.permutation(len(y))[:len(y) // 2]; B = np.setdiff1d(np.arange(len(y)), A)
r3 = lambda p: f'halfA {rmse(p[A], y[A]):.4f}  halfB {rmse(p[B], y[B]):.4f}  full {rmse(p, y):.4f}'
I, L = pool([(CI, CL), (HI, HL)], [0.8, 0.2])
print('baseline (hard mask 0.99, excl 0.9, wc 0.8, T 0.75):', r3(predict_excl(M, known_mask(P('out', 'pseudo_cc_noheld.npz'), 0.99, rows), I, L, pl, 0.75, 0.9)[0]), flush=True)
base = base_mask(); lu = unl_logw(P('out', 'softmask', 'pseudo_cc_noheld_top.npz'), base, True, k=g.k)
I, L = fast_pool([(CI, CL), (HI, HL)], [g.wc, 1 - g.wc])
p = predict_soft(M, np.where(base, 0.0, -np.inf) + g.au * lu, I, L, pl, g.T, alpha_s=g.a_s, ks=g.ks, T_s=g.T_s, floor=g.floor)
print('soft', vars(g), r3(p))
