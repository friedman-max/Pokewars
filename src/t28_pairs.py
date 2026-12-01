"""t28: candidate look-alike pairs = top-2 pairs of held+test images, ranked by ambiguity mass sum(p2) (p2 = 2nd prob),
plus mask similarity of the two classes' variants (max IoU over variant pairs, P(variant) from kaggle/synth_ds/gen.npz).
  python -I t28_pairs.py -> out/t28/cand.log"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
from tgap_lib import lognorm

c2d = np.load(P('out', 'provenance', 'assets', 'class_to_dex_checked.npy'))
pk = pd.read_csv(P('data', 'pokeapi', 'pokemon.csv')).set_index('id').identifier
nm = lambda c: pk.get(int(c2d[c]), '?')
acc = {}
for s, w in (('unl', 1.0), ('test', 1.0)):
    z = np.load(P('probs', f'tmpl20_{s}_top32.npz')); I = z['idx'].astype(int); L = lognorm(z['logp'].astype(np.float64))
    p2 = np.exp(L[:, 1]); t2 = np.sort(I[:, :2], 1)
    for (a, b), q in zip(map(tuple, t2), p2):
        r = acc.setdefault((a, b), [0., 0, 0, 0.]); r[0] += q; r[1 if s == 'unl' else 2] += 1; r[3] += q > 0.05
g = np.load(P('kaggle', 'synth_ds', 'gen.npz')); vc, vv, vw = g['vc'], g['vv'], g['vw']
Mk = np.load(P('kaggle', 'tgpu', 'ds', 'masks.npz'))['masks']
def var(c): m = vc == c; return vv[m], vw[m] / vw[m].sum()
def sim(a, b):
    va, wa = var(a); vb, wb = var(b)
    A = Mk[va].reshape(len(va), -1) > 127; B = Mk[vb].reshape(len(vb), -1) > 127
    inter = A.astype(np.float32) @ B.T.astype(np.float32); uni = A.sum(1)[:, None] + B.sum(1)[None] - inter
    iou = inter / uni
    # mass of a's variants that have a near-identical (IoU>.9) twin in b, and vice versa
    return iou.max(), (wa * (iou.max(1) > 0.9)).sum(), (wb * (iou.max(0) > 0.9)).sum()
rows = sorted(acc.items(), key=lambda kv: -kv[1][0])[:40]
out = []
for (a, b), (m, nh, nt, namb) in rows:
    mx, sa, sb = sim(a, b)
    print(f'{a:4d} {b:4d} {nm(a):24s} {nm(b):24s} sum_p2 {m:7.2f} held {nh:4d} test {nt:5d} p2>.05 {namb:4.0f} | maxIoU {mx:.3f} twin-mass {sa:.2f}/{sb:.2f}')
    out.append(dict(a=int(a), b=int(b), sum_p2=m, nh=nh, nt=nt, maxiou=float(mx), twin=[float(sa), float(sb)]))
json.dump(out, open(P('out', 't28', 'cand.json'), 'w'))
