"""t30: rows driving the labeled-pair floor (lfloor 7) gain/loss."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P, N
import t30_eval as E
from softmask import base_mask
env = E.C.held_env('tmpl20', E.DEF['Mh']); env.__class__ = E.Env2; y = env.y; base = base_mask()
p29 = np.load(P('out', 't30', 'p29_held.npy')); p = E.run(env, E.parse('x;lfloor=7'), base)
g = (p29 - y) ** 2 - (p - y) ** 2; o = np.argsort(-np.abs(g))[:12]
tr = pd.read_csv(P('data', 'train.csv')); lab = tr[tr.pokemon_id1.notna()]
ly = dict(zip(zip(lab.pokemon_id1.values.astype(int) - 1, lab.pokemon_id2.values.astype(int) - 1), lab.result.values))
Ln = E.C.lognorm(env.L)
print('total gain', g.sum(), 'top12', g[o].sum())
for r in o:
    a, b = env.pairs[r]; i, j = env.I[a, 0], env.I[b, 0]
    print(f'row {r} half {r % 2 + 1} gain {g[r]:+.2f} y {y[r]:.2f} p29 {p29[r]:.2f} new {p[r]:.2f} top pair ({i},{j}) p1 {np.exp(Ln[a,0]):.4f}/{np.exp(Ln[b,0]):.4f} '
          f'labeled? {(i, j) in ly} lab y {ly.get((i, j), np.nan):.2f} M {env.M[i, j]:.2f}')
