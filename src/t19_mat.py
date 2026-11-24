"""t19: held evaluation of a held-clean matchup matrix (and optional held mask pseudo) with fixed tmpl posteriors (default tmpl18d).
  python -I t19_mat.py --M ../out/t19/nh_ens_M.npy [--hpseudo F] [--tag tmpl18d]
Prints held RMSE (halves) and dSSE vs the default held-clean matrix out/mat2/fin_nh_ens_M.npy (3 seeds) and the 6-seed old ensemble."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
from t13_erran import load, run, held_lu

ap = argparse.ArgumentParser(); ap.add_argument('--M', nargs='+', default=[]); ap.add_argument('--hpseudo', default=None); ap.add_argument('--tag', default='tmpl18d')
g = ap.parse_args(); d = load(['tmpl12'])
zh = np.load(P('probs', f'{g.tag}_unl_top32.npz')); zt = np.load(P('probs', f'{g.tag}_test_top32.npz'))
Ih, Lh, It, Lt = zh['idx'].astype(np.int64), zh['logp'], zt['idx'].astype(np.int64), zt['logp']
y = d['y']; dd = dict(d, It=It, Lt=Lt)
old6 = [P('out', 'mat2', f'fin_nh{s}_M.npy') for s in (1, 2, 3)] + [P('out', 't13', f'm_nh{s}_M.npy') for s in (4, 5, 6)]
Ms = {'fin_nh_ens(3)': d['M'], 'old6': np.mean([np.load(f) for f in old6], 0).astype(np.float64)}
for f in g.M: Ms[os.path.basename(f)] = np.load(f).astype(np.float64)
lus = {'v3_noheld': d['lu']}
if g.hpseudo: lus[os.path.basename(g.hpseudo)] = held_lu(g.hpseudo)
ref = None
for ln, lu in lus.items():
    for mn, M in Ms.items():
        p = run(dd, Ih, Lh, M=M, lu=lu); e = (p - y) ** 2
        if ref is None: ref = e
        de = e - ref
        print(f'{g.tag} M={mn:22s} lu={ln:18s} held {np.sqrt(e.mean()):.4f} ({np.sqrt(e[0::2].mean()):.4f}/{np.sqrt(e[1::2].mean()):.4f}) '
              f'dSSE vs fin_nh_ens {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f})', flush=True)
