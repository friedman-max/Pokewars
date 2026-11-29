"""t21: tmpl21 = tmpl20 posteriors (probs/tmpl20_{unl,test}_top32.npz) + a new test-side matchup matrix.
  python -I t21_build.py --M ../out/t21/all_mix_M.npy [--Mh ../out/t21/nh_mix_M.npy] --tag tmpl21
Checks that the tmpl20 replica (models/matrix_ens_ps3.npy) reproduces submissions/tgap_tmpl20.csv, then writes
submissions/tgap_<tag>.csv (row_ids checked against tmpl20) and probs/<tag>_* (copies of the tmpl20 posteriors).
--Mh: held-clean twin, prints the held score with tmpl20 posteriors."""
import os, sys, shutil
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np, pandas as pd
from pipeline import P, test_pairs
from softmask import base_mask, unl_logw, predict_soft

ap = argparse.ArgumentParser(); ap.add_argument('--M', required=True); ap.add_argument('--Mh', default=None); ap.add_argument('--tag', default='tmpl21')
g = ap.parse_args()
zt = np.load(P('probs', 'tmpl20_test_top32.npz')); It, Lt = zt['idx'].astype(np.int64), zt['logp'].astype(np.float64)
base = base_mask(); lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
tp, _ = test_pairs()
sub = lambda M_: predict_soft(M_, lu, It, Lt, tp, 1.0, alpha_s=1.0, ks=8, T_s=0.0)
r20 = pd.read_csv(P('submissions', 'tgap_tmpl20.csv'))
q = sub(np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64))
print('check: tmpl20 replica vs submissions/tgap_tmpl20.csv max abs diff %.2e' % np.abs(q - r20.result.values).max(), flush=True)
p = sub(np.load(g.M).astype(np.float64))
ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p
assert (ss.iloc[:, 0].values == r20.iloc[:, 0].values).all() and len(ss) == len(r20)
out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
for s in ('unl', 'test'):
    for ext in ('_top32.npz', '_names.csv'): shutil.copy(P('probs', f'tmpl20_{s}{ext}'), P('probs', f'{g.tag}_{s}{ext}'))
print(out, 'rows %d mean %.4f std %.4f; rms diff vs tmpl20 %.4f; max abs diff %.3f' % (len(p), p.mean(), p.std(),
      np.sqrt(np.mean((p - r20.result.values) ** 2)), np.abs(p - r20.result.values).max()))
if g.Mh:
    from t13_erran import load, run, hs
    d = load(['tmpl12']); zh = np.load(P('probs', 'tmpl20_unl_top32.npz'))
    d.update(Ih=zh['idx'].astype(np.int64), Lh=zh['logp'].astype(np.float64), It=It, Lt=Lt)
    print('held (tmpl20 posteriors, held-clean twin):', hs(run(d, M=np.load(g.Mh).astype(np.float64)), d['y']))
