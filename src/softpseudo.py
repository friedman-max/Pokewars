"""Variant of pseudo.py that saves the full top-32 beliefs (idx + prob) instead of argmax+conf.
Same algorithm and defaults as the run that produced out/pseudo_cc*.npz
(prior cnn+committee, tags cnn1, wc 0.85, sigma 0.4, matrix_ens_abd).
Usage: python softpseudo.py --out ../out/softmask/pseudo_cc_noheld_top.npz --exclude_held 1
Output: names, idx (n,32) int16, prob (n,32) float32, label, conf (label/conf identical to pseudo.py)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import argparse, numpy as np, pandas as pd
from pipeline import *
ap = argparse.ArgumentParser(); ap.add_argument('--prior', default='cnn+committee'); ap.add_argument('--sigma', type=float, default=0.4)
ap.add_argument('--out', required=True); ap.add_argument('--T', type=float, default=1.0)
ap.add_argument('--exclude_held', type=int, default=0); ap.add_argument('--matrix', default='matrix_ens_abd.npy'); ap.add_argument('--tags', default='cnn1'); ap.add_argument('--wc', type=float, default=0.85)
ap.add_argument('--rounds', type=int, default=2)
g = ap.parse_args()
M = np.load(P('models', g.matrix)) if not g.matrix.startswith('..') else np.load(g.matrix); mask = known_mask()
names = pd.read_csv(P('probs', 'cnn1_unl_names.csv')).iloc[:, 0].values
pos = {n: i for i, n in enumerate(names)}
def tag_unl(t):
    I_, L_ = load_topk(P('probs', f'{t}_unl_top32.npz')); nm = pd.read_csv(P('probs', f'{t}_unl_names.csv')).iloc[:, 0].values
    d = {n: i for i, n in enumerate(nm)}; o = np.array([d[x] for x in names]); return I_[o], L_[o]
tags = g.tags.split(',')
I, L = tag_unl(tags[0]) if len(tags) == 1 else pool([tag_unl(t) for t in tags], [1 / len(tags)] * len(tags))
if g.prior == 'cnn+committee':
    hn = held_names(); CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
    sel = np.array([pos[n] for n in hn])
    PI, PL = pool([(CI, CL), (I[sel], L[sel])], [g.wc, 1 - g.wc]); I[sel], L[sel] = PI, PL
tr = pd.read_csv(P('data', 'train.csv'))
u = tr[tr.pokemon_id1.isna()]
if g.exclude_held: u = u.drop(index=held()[2])
a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2]); y = u.result.values
lp_prior = (L - L.max(1, keepdims=True)) / g.T
def norm(lq): lq = lq - lq.max(1, keepdims=True); q = np.exp(lq); return q / q.sum(1, keepdims=True)
belief = norm(lp_prior.copy())
Mf = M.astype(np.float32); Wm = mask.astype(np.float32)
for rnd in range(g.rounds):
    msg1 = np.zeros((len(a), 32)); msg2 = np.zeros((len(a), 32))
    for s in range(0, len(a), 4000):
        aa, bb, yy = a[s:s+4000], b[s:s+4000], y[s:s+4000]
        i1, i2 = I[aa], I[bb]
        sub = Mf[i1[:, :, None], i2[:, None, :]]; w = Wm[i1[:, :, None], i2[:, None, :]]
        lik = w * np.exp(-((yy[:, None, None] - sub) ** 2) / (2 * g.sigma ** 2)) + 1e-12
        msg1[s:s+4000] = np.log(np.einsum('nij,nj->ni', lik, belief[bb]) + 1e-300)
        msg2[s:s+4000] = np.log(np.einsum('nij,ni->nj', lik, belief[aa]) + 1e-300)
    acc = lp_prior.copy()
    np.add.at(acc, a, msg1); np.add.at(acc, b, msg2)
    belief = norm(acc)
    print('round', rnd, flush=True)
o = np.argsort(-belief, 1); idx = np.take_along_axis(I, o, 1); prob = np.take_along_axis(belief, o, 1).astype(np.float32)
np.savez(g.out, names=names, idx=idx.astype(np.int16), prob=prob, label=idx[:, 0], conf=prob[:, 0])
print('saved', g.out)
