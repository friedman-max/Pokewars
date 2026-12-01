"""t28: rank look-alike pairs by held SSE at stake (tmpl26 config).
For each unordered pair {a,b} that is (truth, top-1) of a wrong held image (pseudo-truth conf > 0.99):
  swap  = dSSE of swapping the truth into rank 0 for the wrong images of that pair
  orac  = dSSE of an oracle pair specialist: for every held image whose top-2 is {a,b} and truth in {a,b},
          move the pair's combined mass onto the truth (other classes untouched).
  python -I t28_ana.py -> out/t28/ana.log, out/t28/pairs.json"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t28_common import base, score, fmt
from pipeline import P
from tgap_lib import lognorm

d = base(); ref = score(d); print('tmpl26', fmt(ref), flush=True)
I, L, tl, tc = d['Ih'], lognorm(d['Lh']), d['tl'], d['tc']
wrong = np.where((I[:, 0] != tl) & (tc > 0.99))[0]
print('wrong confident', len(wrong), 'all wrong', int((I[:, 0] != tl).sum()))
pairs = {}
for i in wrong: pairs.setdefault(tuple(sorted((int(I[i, 0]), int(tl[i])))), []).append(int(i))
names = open(P('data', 'pokeapi', 'names.txt')).read().split() if os.path.exists(P('data', 'pokeapi', 'names.txt')) else None
res = []
for (a, b), imgs in pairs.items():
    Is = I.copy()
    for i in imgs:
        j = np.where(Is[i] == tl[i])[0]
        if len(j) == 0: continue
        Is[i, [0, j[0]]] = Is[i, [j[0], 0]]
    sw = (score(d, Is, L) - ref).sum()
    # oracle specialist on top-2 == {a,b}
    t2 = np.sort(I[:, :2], 1); m = (t2[:, 0] == a) & (t2[:, 1] == b) & np.isin(tl, [a, b]) & (tc > 0.99)
    Lo = L.copy(); idx = np.where(m)[0]
    for i in idx:
        tot = np.logaddexp(Lo[i, 0], Lo[i, 1]); k = 0 if I[i, 0] == tl[i] else 1
        Lo[i, k] = tot; Lo[i, 1 - k] = tot - 30
    oe = score(d, I, Lo) - ref
    nt2 = int(((t2[:, 0] == a) & (t2[:, 1] == b)).sum())
    res.append(dict(a=a, b=b, nwrong=len(imgs), swap=float(sw), orac=float(oe.sum()), orac_h=[float(oe[0::2].sum()), float(oe[1::2].sum())], ntop2=nt2, nin=int(m.sum())))
res.sort(key=lambda r: r['orac'])
for r in res: print(r, flush=True)
json.dump(res, open(P('out', 't28', 'pairs.json'), 'w'))
