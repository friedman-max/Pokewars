"""Held end-to-end eval of candidate (held-clean) matrices in the pool2_submit.py pipeline:
loglin pool2 of committee+cnn1,cnn2a,cnn2b fit on held pseudo labels (same for every matrix), soft pair exclusion with
held-clean out/softmask/pseudo_cc_noheld_top.npz (held rows dropped), a_s 0.5, ks 8, k 8, au 1.
Usage: python eval_mat2_pool2.py [--Ts 1.5,1.8] M1.npy [M2.npy ...]   ('a+b' averages)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import sys, numpy as np
from pipeline import P, held, rmse
from softmask import base_mask, unl_logw, predict_soft
from pool2 import load_sources, union, label_col, pseudo_truth, fit_stack, combine
tags = ['cnn1', 'cnn2a', 'cnn2b']; cache = P('out', 'mat2', 'pool2_held_cache.npz')
pl, y, rows = held()
if os.path.exists(cache): z = np.load(cache); I, L, lu = z['I'], z['L'], z['lu']
else:
    hs, hn = load_sources(tags, 'held'); cand, F, miss, dup = union(hs)
    lab, ok = pseudo_truth(hn); prm = fit_stack(F, miss, dup, label_col(cand, dup, lab), ok, 'loglin', l2=1e-3)
    I, L = combine(hs, 'loglin', prm)
    base = base_mask(); lu = unl_logw(P('out', 'softmask', 'pseudo_cc_noheld_top.npz'), base, True, k=8)
    lu = np.where(base, 0.0, -np.inf) + lu; np.savez(cache, I=I, L=L, lu=lu)
args = sys.argv[1:]; Ts = [1.5, 1.8, 2.1]
if args[0] == '--Ts': Ts = [float(t) for t in args[1].split(',')]; args = args[2:]
for a in args:
    M = np.mean([np.load(x) for x in a.split('+')], 0).astype(np.float64)
    print(a, ' '.join(f'T{T}: {rmse(predict_soft(M, lu, I, L, pl, T, alpha_s=0.5, ks=8, T_s=0.0), y):.4f}' for T in Ts), flush=True)
