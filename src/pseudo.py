"""Pseudo-label unlabeled TRAIN images using battle results + matchup matrix.
Each unlabeled row (img1, img2, result) gives likelihood over class pairs:
  L(i,j) = mask[i,j] * N(result; M[i,j], sigma).
Image belief = prior(top-32) x product over its rows of sum_j q_other(j) L(i,j)  (2 rounds).
Priors: CNN1 for all unlabeled images; --prior committee also mixes in committee for held images.
Usage: python pseudo.py [--prior cnn|cnn+committee] [--sigma 0.4] [--out ../out/pseudo.npz]
"""
import argparse, numpy as np, pandas as pd
from pipeline import *
ap = argparse.ArgumentParser(); ap.add_argument('--prior', default='cnn'); ap.add_argument('--sigma', type=float, default=0.4)
ap.add_argument('--out', default=P('out', 'pseudo.npz')); ap.add_argument('--T', type=float, default=1.0)
ap.add_argument('--exclude_held', type=int, default=0); ap.add_argument('--matrix', default='matrix_ens_abd.npy'); ap.add_argument('--tags', default='cnn1'); ap.add_argument('--wc', type=float, default=0.85)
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
if g.exclude_held: u = u.drop(index=held()[2])   # leak-free labels for held evaluation
a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2]); y = u.result.values
lp_prior = (L - L.max(1, keepdims=True)) / g.T
def norm(lq): lq = lq - lq.max(1, keepdims=True); q = np.exp(lq); return q / q.sum(1, keepdims=True)
belief = norm(lp_prior.copy())
Mf = M.astype(np.float32); Wm = mask.astype(np.float32)
for rnd in range(2):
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
    newb = norm(acc)
    print('round', rnd, 'argmax changed from prior', float((newb.argmax(1) != 0).mean()),
          'conf>0.95', float((newb.max(1) > 0.95).mean()), flush=True)
    belief = newb
lab = I[np.arange(len(I)), belief.argmax(1)]; conf = belief.max(1)
np.savez(args := g.out, names=names, label=lab, conf=conf)
cnt = np.bincount(lab[conf > 0.95], minlength=N); print('per-class count (conf>0.95) min/mean/max', cnt.min(), cnt.mean(), cnt.max())
# quality check vs committee on held images (only meaningful with --prior cnn)
hn = held_names(); CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
sel = np.array([pos[n] for n in hn]); cm = CI[:, 0]; cconf = np.exp(CL[:, 0])
for th in [0.0, 0.9, 0.95, 0.99]:
    k = conf[sel] > th; kk = k & (cconf > 0.99)
    print(f'conf>{th}: kept {k.mean():.3f}, agree w/ committee {np.mean(lab[sel][k]==cm[k]):.4f}, agree where committee>0.99 {np.mean(lab[sel][kk]==cm[kk]):.4f}')
print('CNN-prior-only agreement w/ committee', float(np.mean(I[sel, 0] == cm)))
