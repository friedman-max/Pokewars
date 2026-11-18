import numpy as np
from pipeline import *
M = np.load(P('models', 'matrix_ens_abd.npy')); pl, y, rows = held()
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
m = known_mask(P('out', 'pseudo_cc_noheld.npz'), 0.99, rows)
for T in [0.7, 1.0]:
    print('mask T', T, rmse(predict(M, m, CI, CL, pl, T), y))
    for c in [0.9, 0.99, 0.999]:
        p, n = predict_excl(M, m, CI, CL, pl, T, c); print(' excl conf', c, 'n', n, rmse(p, y), flush=True)
