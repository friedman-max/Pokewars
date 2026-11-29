"""t21 phase 1: SSE decomposition and oracles at tmpl20 recognition (held replica), matrix = held-clean twin.
  python -I t21_diag.py [--M out/...npy] [--tag tmpl20]
Pseudo-truth = out/pseudo3/v3_top.npz (uses held results: analysis only)."""
import os, sys
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np
from pipeline import P
from t13_erran import load, run, hs, fix
from tgap_lib import lognorm

ap = argparse.ArgumentParser(); ap.add_argument('--M', default=None); ap.add_argument('--tag', default='tmpl20')
g = ap.parse_args()
d = load(['tmpl12'])
old6 = [P('out', 'mat2', f'fin_nh{s}_M.npy') for s in (1, 2, 3)] + [P('out', 't13', f'm_nh{s}_M.npy') for s in (4, 5, 6)]
d['M'] = np.load(g.M).astype(np.float64) if g.M else np.mean([np.load(f) for f in old6], 0).astype(np.float64)
zh = np.load(P('probs', f'{g.tag}_unl_top32.npz')); zt = np.load(P('probs', f'{g.tag}_test_top32.npz'))
d.update(Ih=zh['idx'].astype(np.int64), Lh=zh['logp'].astype(np.float64), It=zt['idx'].astype(np.int64), Lt=zt['logp'].astype(np.float64))
y, pl, M, tl, tc = d['y'], d['pl'], d['M'], d['tl'], d['tc']; a, b = pl[:, 0], pl[:, 1]; n = len(y)
p = run(d); SSE = ((p - y) ** 2).sum(); print('baseline held', hs(p, y), 'MSE %.4f' % (SSE / n), flush=True)
cor = d['Ih'][:, 0] == tl; tok = tc > 0.99
print(f'images {len(tl)} top1==truth {cor.mean():.4f}; wrong {int((~cor).sum())} (truth conf>0.99: {int((~cor & tok).sum())})')
nc = cor[a].astype(int) + cor[b]; cat = np.where(nc == 2, 'both_ok', np.where(nc == 1, 'one_wrong', 'both_wrong'))
for c in ['both_ok', 'one_wrong', 'both_wrong']:
    m = cat == c; e = (p - y)[m] ** 2
    print(f'  {c:10s} n={m.sum():6d} ({m.mean()*100:5.2f}%) rmse_in {np.sqrt(e.mean()):.4f} SSE share {e.sum()/SSE*100:5.1f}% MSE contrib {e.sum()/n:.4f}')
m = (cat == 'both_ok') & tok[a] & tok[b]; mt = M[tl[a[m]], tl[b[m]]]
em, ep = mt - y[m], p[m] - mt
print(f'  both_ok&conf: n={m.sum()} rmse(M_true-y) {np.sqrt((em**2).mean()):.4f} rmse(p-M_true) {np.sqrt((ep**2).mean()):.4f}; '
      f'MSE contrib/n: matrix {(em**2).sum()/n:.4f} spread {(ep**2).sum()/n:.4f} cross {2*(em*ep).sum()/n:.4f}')
q = y[m] / 10
for nb in (2048, 1024):
    print(f'  binomial noise floor n={nb}: rmse {np.sqrt(np.mean(100*q*(1-q)/nb)):.4f} (MSE contrib/n {np.sum(100*q*(1-q)/nb)/n:.5f})')
allimg = np.arange(len(tl))
def go(nm, I, L, **kw):
    r = run(d, I, L, **kw); e = (r - y) ** 2; print(f'  {nm:44s} {hs(r, y)} dSSE {e.sum()-SSE:+.1f}', flush=True); return r
go('oracle IDs (one-hot truth), current M', *fix(d, allimg))
Mp = M.copy(); Mp[tl[a], tl[b]] = y; Mp[tl[b], tl[a]] = 10 - y
go('oracle M at true pairs, current IDs', d['Ih'], d['Lh'], M=Mp)
go('both oracles', *fix(d, allimg), M=Mp)
# matrix replaced by observed truth only where the truth is noise-free equivalent: M_true + noise -> show half way
Mh = M.copy(); Mh[tl[a], tl[b]] = 0.5 * (M[tl[a], tl[b]] + y); Mh[tl[b], tl[a]] = 10 - Mh[tl[a], tl[b]]
go('M halfway to truth at true pairs, current IDs', d['Ih'], d['Lh'], M=Mh)
np.savez(P('out', 't21', 'diag.npz'), p=p, cat=cat)
