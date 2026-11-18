"""Does Sinkhorn class-balancing improve accuracy on a pool with known exact class counts?
Pool: 68,675 unlabeled TRAIN images (exactly 67/class). Truth proxy: high-confidence pseudo-labels.
"""
import numpy as np, pandas as pd
from pipeline import *

def sinkhorn_sparse(I, L, T, target, iters=200, damp=1.0):
    lq = (L - L.max(1, keepdims=True)) / T; Q = np.exp(lq); Q /= Q.sum(1, keepdims=True)
    v = np.ones(N)
    for _ in range(iters):
        R = Q * v[I]; R /= R.sum(1, keepdims=True)
        col = np.bincount(I.ravel(), R.ravel(), minlength=N)
        v *= (target / np.maximum(col, 1e-9)) ** damp
    R = Q * v[I]; return R / R.sum(1, keepdims=True)

if __name__ == '__main__':
    z = np.load(P('out', 'pseudo_cnn.npz'), allow_pickle=True)
    I, L = load_topk(P('probs', 'cnn1_unl_top32.npz'))
    truth = z['label']; ok = z['conf'] > 0.99
    tgt = np.full(N, len(I) / N)
    print('n', len(I), 'eval on', ok.sum())
    print('plain acc', float((I[ok, 0] == truth[ok]).mean()))
    for T in [0.5, 1.0, 2.0]:
        for damp in [1.0, 0.5]:
            R = sinkhorn_sparse(I, L, T, tgt, 200, damp)
            pred = I[np.arange(len(I)), R.argmax(1)]
            print(f'T {T} damp {damp} acc', float((pred[ok] == truth[ok]).mean()), flush=True)
