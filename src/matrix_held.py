"""Held end-to-end RMSE for alternative matrices (averaged if several). Usage: python matrix_held.py A_M.npy [B_M.npy ...]"""
import sys, numpy as np
from pipeline import *
pl, y, rows = held()
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
import os; m = known_mask(P('out', os.environ.get('PZ', 'pseudo_cc_noheld.npz')), 0.99, rows)
for name, M in [('ens_abd', np.load(P('models', 'matrix_ens_abd.npy'))), ('new', np.mean([np.load(f) for f in sys.argv[1:]], 0))]:
    print(name, ' '.join(f'T{T}: {predict_excl(M, m, CI, CL, pl, T, 0.9)[0].__sub__(y).__pow__(2).mean()**.5:.4f}' for T in [0.6, 0.7, 0.8]), flush=True)
