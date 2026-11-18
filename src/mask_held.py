"""Held eval of the extended pair mask (exclude pseudo-labeled unlabeled-battle pairs, held rows left out)."""
import sys, numpy as np
from pipeline import *
M = np.load(P('models', 'matrix_ens_abd.npy'))
pl, y, rows = held()
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
m0 = known_mask(); print('base allowed', m0.sum())
for T in [0.5, 0.7]: print('base T', T, rmse(predict(M, m0, CI, CL, pl, T), y), flush=True)
for pz in sys.argv[1:]:
    for c in [0.9, 0.99]:
        m = known_mask(P('out', pz), c, rows)
        print(pz, 'conf', c, 'allowed', m.sum(), ' '.join(f'T{T}: {rmse(predict(M, m, CI, CL, pl, T), y):.4f}' for T in [0.5, 0.7, 1.0]), flush=True)
