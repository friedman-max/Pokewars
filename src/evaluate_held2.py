"""Held eval with the current best pipeline (held-clean matrix fnh_ens_M, pseudo mask, in-set exclusion).
Usage: python evaluate_held2.py TAG [TAG ...]   (TAG -> probs/TAG_unl_top32.npz + probs/TAG_unl_names.csv)
Pools committee + all TAGs (equal weight among CNNs) at several committee weights."""
import sys, numpy as np, pandas as pd
from pipeline import *
import os; M = np.load(P('out', 'hyb', os.environ.get('HM', 'fnh_ens_M.npy'))); pl, y, rows = held()
m = known_mask(P('out', 'pseudo_cc_noheld.npz'), 0.99, rows)
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
ev = lambda I, L, T: rmse(predict_excl(M, m, I, L, pl, T, 0.9)[0], y)
print('committee', ' '.join(f'T{T}: {ev(CI, CL, T):.4f}' for T in [0.7, 0.8]), flush=True)
hn = held_names(); srcs = []
for tag in sys.argv[1:]:
    UI, UL = load_topk(P('probs', f'{tag}_unl_top32.npz'))
    un = pd.read_csv(P('probs', f'{tag}_unl_names.csv')).iloc[:, 0].values
    pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in hn])
    HI, HL = UI[sel], UL[sel]; srcs.append((HI, HL))
    print(tag, 'agree w/ committee', float((HI[:, 0] == CI[:, 0]).mean()), 'alone T1', f'{ev(HI, HL, 1.0):.4f}', flush=True)
if srcs:
    for wc in [0.3, 0.5, 0.7, 0.85]:
        I, L = pool([(CI, CL)] + srcs, [wc] + [(1 - wc) / len(srcs)] * len(srcs))
        print('pool wc', wc, ' '.join(f'T{T}: {ev(I, L, T):.4f}' for T in [0.6, 0.8, 1.0]), flush=True)
