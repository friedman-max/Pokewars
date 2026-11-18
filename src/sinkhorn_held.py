"""Validate sparse Sinkhorn class balancing on held battles.
Target class counts for the held images come from battle-based pseudo-labels (proxy for exact counts;
on test the counts are known exactly: 156/157 per class).
Usage: python sinkhorn_held.py [pseudo_npz]
"""
import sys, numpy as np, pandas as pd
from pipeline import *
from balance_test import sinkhorn_sparse
M = np.load(P('models', 'matrix_ens_abd.npy')); mask = known_mask()
pl, y, _ = held()
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
z = np.load(sys.argv[1] if len(sys.argv) > 1 else P('out', 'pseudo_cc.npz'), allow_pickle=True)
pos = {n: i for i, n in enumerate(z['names'])}; sel = np.array([pos[n] for n in held_names()])
truth = z['label'][sel]; tgt = np.bincount(truth, minlength=N).astype(float)
print('held imgs', len(CI), 'target count min/max', tgt.min(), tgt.max())
print('committee top1 vs pseudo', float((CI[:, 0] == truth).mean()))
for T in [0.5, 0.7]: print('base T', T, rmse(predict(M, mask, CI, CL, pl, T), y), flush=True)
for T1 in [0.7, 1.0, 1.5]:
    for damp in [1.0, 0.5]:
        R = sinkhorn_sparse(CI, CL, T1, tgt, 300, damp)
        acc = float((CI[np.arange(len(CI)), R.argmax(1)] == truth).mean())
        LR = np.log(np.maximum(R, 1e-30)).astype(np.float32)
        res = [rmse(predict(M, mask, CI, LR, pl, T2), y) for T2 in [0.5, 0.7, 1.0]]
        print(f'sink T1 {T1} damp {damp} acc {acc:.4f} rmse(T2=.5/.7/1) ' + ' '.join(f'{r:.4f}' for r in res), flush=True)
