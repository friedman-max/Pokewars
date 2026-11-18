"""Held end-to-end eval of candidate matrices (held-clean!). Pool = committee + cnn2a at wc (default 0.8), mask pseudo_cc_noheld 0.99, predict_excl 0.9.
Usage: python eval_mat2.py [--wc 0.8] M1.npy [M2.npy ...]   (an arg 'a+b' averages matrices a and b)"""
import sys, os, numpy as np, pandas as pd
from pipeline import *
args = sys.argv[1:]; wc = 0.8
if args[0] == '--wc': wc = float(args[1]); args = args[2:]
pl, y, rows = held()
m = known_mask(P('out', 'pseudo_cc_noheld.npz'), 0.99, rows)
cache = P('out', 'mat2', f'pool_cnn2a_wc{wc}.npz')
if os.path.exists(cache): z = np.load(cache); I, L = z['I'], z['L']
else:
    CI, CL = load_topk(P('probs', 'committee_held_top32.npz')); hn = held_names()
    UI, UL = load_topk(P('probs', 'cnn2a_unl_top32.npz'))
    un = pd.read_csv(P('probs', 'cnn2a_unl_names.csv')).iloc[:, 0].values
    pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in hn])
    I, L = pool([(CI, CL), (UI[sel], UL[sel])], [wc, 1 - wc]); np.savez(cache, I=I, L=L)
for a in args:
    M = np.mean([np.load(x) for x in a.split('+')], 0)
    print(a, ' '.join(f'T{T}: {rmse(predict_excl(M, m, I, L, pl, T, 0.9)[0], y):.4f}' for T in [0.7, 0.75, 0.8]), flush=True)
