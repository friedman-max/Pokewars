"""Build the pseudo-label CSV for the next CNN kernel: confident unlabeled-train labels (held images excluded,
from a pseudo.py npz) + confident test labels from pooled test posteriors (committee [+ CNN tags]).
Usage: python make_pseudo_ds.py OUT.csv --unl ../out/pseudo_cc.npz [--tags cnn2a,cnn2b --wc 0.5] [--uconf 0.95 --tconf 0.9]"""
import argparse, numpy as np, pandas as pd
from pipeline import *
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--unl', required=True)
ap.add_argument('--tags', default=''); ap.add_argument('--wc', type=float, default=1.0)
ap.add_argument('--uconf', type=float, default=0.95); ap.add_argument('--tconf', type=float, default=0.9)
g = ap.parse_args()
z = np.load(g.unl, allow_pickle=True); hs = set(held_names())
ku = (z['conf'] > g.uconf) & np.array([n not in hs for n in z['names']])
I, L = load_topk(P('probs', 'committee_test_top32.npz')); _, tn = test_pairs()
if g.tags:
    src = [(I, L)]
    for t in g.tags.split(','):
        TI, TL = load_topk(P('probs', f'{t}_test_top32.npz'))
        tnm = pd.read_csv(P('probs', f'{t}_test_names.csv')).iloc[:, 0].values; assert (tnm == tn).all(), 'test name order mismatch'
        src.append((TI, TL))
    I, L = pool(src, [g.wc] + [(1 - g.wc) / (len(src) - 1)] * (len(src) - 1))
q = np.exp(L - L.max(1, keepdims=True)); q /= q.sum(1, keepdims=True); kt = q[:, 0] > g.tconf
df = pd.concat([pd.DataFrame({'name': z['names'][ku], 'label': z['label'][ku]}), pd.DataFrame({'name': tn[kt], 'label': I[kt, 0]})])
df.to_csv(g.out, index=False); print('unl', ku.sum(), 'test', kt.sum(), 'total', len(df))
