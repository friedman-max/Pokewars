"""Montage of held template-wrong images: image | truth fit | smoothed truth residual | wrong fit | wrong residual.
  python tmpl5_mont.py --sel big|low --n 40 --out ../out/tmpl5/mont_big.png"""
import os, sys, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl5_diag import *
ap = argparse.ArgumentParser(); ap.add_argument('--sel', default='big'); ap.add_argument('--n', type=int, default=40)
ap.add_argument('--out', required=True); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--save', default=None)
g = ap.parse_args()
R = np.load(os.path.join(O5, 'diag_rows.npy')); nf = len(FCOLS)
tw = (R[:, 3] != R[:, 1]) & ~np.isnan(R[:, 4])
m = tw & (R[:, 4] < -10) if g.sel == 'big' else tw & (R[:, 6 + 3] < 27) if g.sel == 'low' else tw
idx = np.where(m)[0]; rng = np.random.default_rng(g.seed)
if g.sel == 'low': idx = idx[np.argsort(R[idx, 6 + 3])]
idx = idx[:g.n] if g.sel == 'low' else rng.choice(idx, min(g.n, len(idx)), replace=False)
d = pooled(); cv, M = class_variants(); meta = json.load(open(os.path.join(A, 'variants_meta.json')))['meta']
ims = R[idx, 0].astype(int); X = images(d['hn'][ims], 'train')
pairs = np.array([(i, int(R[j, 1])) for i, j in enumerate(idx)] + [(i, int(R[j, 3])) for i, j in enumerate(idx)])
s, par, mu = fit_pairs(X, pairs, cv, M); n = len(idx)
if g.save: np.savez(g.save, idx=idx, s=s, mu=mu, **{k: v for k, v in par.items()})
rt = smooth_res(X, mu[:n], par['sig'][:n]); rw = smooth_res(X, mu[n:], par['sig'][n:])
lab = [f"t{int(R[j,1])}/{meta[par['vid'][i]]['kind']} w{int(R[j,3])}/{meta[par['vid'][n+i]]['kind']} d{s[i]-s[n+i]:.0f} sg{par['sig'][i]:.0f} b{par['blur'][i]:.1f}" for i, j in enumerate(idx)]
montage(g.out, X, [(mu[:n], 'img'), (rt, 'res'), (mu[n:], 'img'), (rw, 'res')], ['truth fit', 'truth res', 'wrong fit', 'wrong res', lab])
print('refit gap (truth - wrong):', np.round(s[:n] - s[n:], 1), '\nstored gap', np.round(R[idx, 4], 1))
