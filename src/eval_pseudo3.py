"""Held end-to-end RMSE of candidate held-clean pseudo-label files (softpseudo format, held rows excluded) used for the
soft pair mask, in the held replica of the best pipeline (same as eval_mat2_pool2.py: pool2 loglin committee+cnn1,cnn2a,cnn2b
I/L from out/mat2/pool2_held_cache.npz, held-clean matrix out/mat2/fin_nh_ens_M.npy, a_s 0.5, ks 8, k 8, T_s 0).
Usage: python eval_pseudo3.py [--Ts 1.5,1.8] [--k 8] [--au 1] [--uT 1] P1.npz [P2.npz ...]"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import argparse, numpy as np
from pipeline import P, held, rmse
from softmask import base_mask, unl_logw, predict_soft
ap = argparse.ArgumentParser(); ap.add_argument('files', nargs='+'); ap.add_argument('--Ts', default='1.5,1.8,2.1')
ap.add_argument('--k', type=int, default=8); ap.add_argument('--au', type=float, default=1.0); ap.add_argument('--uT', type=float, default=1.0)
ap.add_argument('--matrix', default=P('out', 'mat2', 'fin_nh_ens_M.npy'))
g = ap.parse_args(); Ts = [float(t) for t in g.Ts.split(',')]
pl, y, rows = held()
z = np.load(P('out', 'mat2', 'pool2_held_cache.npz')); I, L = z['I'], z['L']
M = np.load(g.matrix).astype(np.float64); base = base_mask()
for f in g.files:
    lu = np.where(base, 0.0, -np.inf) + g.au * unl_logw(f, base, True, k=g.k, T=g.uT)
    print(os.path.basename(f), ' '.join(f'T{T}: {rmse(predict_soft(M, lu, I, L, pl, T, alpha_s=0.5, ks=8, T_s=0.0), y):.4f}' for T in Ts), flush=True)
