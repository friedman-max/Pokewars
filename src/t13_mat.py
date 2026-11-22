"""t13: score held-clean matchup matrices on the tmpl12 held replica.
  python t13_mat.py M1.npy[,M2.npy...] [--avg 1] [--hpseudo F]
For each matrix (or their average with --avg): true-ID error on held rows whose both images have confident
pseudo-truth (v3 full labels, analysis only), and the end-to-end held RMSE (tgap2 held recipe, T 1, a_s 1)."""
import os, sys
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np
from pipeline import P, rmse
from t13_erran import load, run, hs, held_lu

ap = argparse.ArgumentParser(); ap.add_argument('mats'); ap.add_argument('--avg', type=int, default=0)
ap.add_argument('--hpseudo', default=None); ap.add_argument('--tags', default='tmpl12'); ap.add_argument('--truth', default=None)
ap.add_argument('--Ts', default='1.0')
g = ap.parse_args()
d = load(g.tags.split(','), g.truth, hpseudo=g.hpseudo)
y, pl = d['y'], d['pl']; a, b = pl[:, 0], pl[:, 1]; tl = d['tl']; tok = d['tc'] > 0.99
cor = d['Ih'][:, 0] == tl; rok = tok[a] & tok[b]; bok = rok & cor[a] & cor[b]
h0 = np.zeros(len(y), bool); h0[::2] = True
fs = g.mats.split(',')
Ms = [np.load(f if os.path.isabs(f) else P(f)).astype(np.float64) for f in fs]
if g.avg: Ms = [np.mean(Ms, 0)]; fs = ['avg(' + ','.join(os.path.basename(f) for f in fs) + ')']
for f, M in zip(fs, Ms):
    mt = M[tl[a], tl[b]]
    e = f'trueID rmse rok {rmse(mt[rok], y[rok]):.4f} (h0 {rmse(mt[rok & h0], y[rok & h0]):.4f} h1 {rmse(mt[rok & ~h0], y[rok & ~h0]):.4f})'
    res = ' '.join(f'T{T}: {hs(run(d, M=M, T=float(T)), y)}' for T in g.Ts.split(','))
    print(f'{f}\n   {e}  held {res}', flush=True)
