"""t30: which held rows gain from the unl floor, and what the excluding unlabeled battle looks like."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, held
import t29_comb as C
from softmask import unl_rows
env = C.held_env('tmpl20', P('out', 't25', 'nh_h10_M.npy')); y = env.y
p29 = np.load(P('out', 't30', 'p29_held.npy')); p26 = np.load(P('out', 't29', 'p26_held.npy'))
g = (p26 - y) ** 2 - (p29 - y) ** 2; o = np.argsort(-np.abs(g))[:14]
ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64); M = env.M
z = np.load(P('out', 'pseudo3', 'v3_noheld_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
u = unl_rows(True); ua = np.array([pos[x] for x in u.noisy_image1]); ub = np.array([pos[x] for x in u.noisy_image2])
key = {}
for r, (x, w) in enumerate(zip(z['label'][ua], z['label'][ub])): key.setdefault((x, w), []).append(r)
for r in o:
    a, b = env.pairs[r]; i, j = env.I[a, 0], env.I[b, 0]; pa, pb = np.exp(C.lognorm(env.L)[a, 0]), np.exp(C.lognorm(env.L)[b, 0])
    s = f'row {r} gain {g[r]:+.1f} y {y[r]:.2f} p26 {p26[r]:.2f} p29 {p29[r]:.2f} top pair ({i},{j}) p1 {pa:.4f}/{pb:.4f} M {M[i,j]:.2f} ML {ML[i,j]:.2f} tc {env.tc[a]:.4f}/{env.tc[b]:.4f} tl==top {env.tl[a]==i}/{env.tl[b]==j}'
    for q in key.get((i, j), []):
        s += (f'\n    unl r{q} y {u.result.values[q]:.2f} conf {z["conf"][ua[q]]:.6f}/{z["conf"][ub[q]]:.6f} '
              f'2nd {z["idx"][ua[q],1]}:{z["prob"][ua[q],1]:.2e}/{z["idx"][ub[q],1]}:{z["prob"][ub[q],1]:.2e} ML at 2nd-alts {ML[z["idx"][ua[q],1], j]:.2f}/{ML[i, z["idx"][ub[q],1]]:.2f}')
    print(s)
