"""t21: tmpl21 = tmpl20 posteriors (probs/tmpl20_{unl,test}_top32.npz) + a new test-side matchup matrix.
  python -I t21_build.py --M ../out/t21/all_mix_M.npy [--Mh ../out/t21/nh_mix_M.npy] --tag tmpl21
Checks that the tmpl20 replica (models/matrix_ens_ps3.npy) reproduces submissions/tgap_tmpl20.csv, then writes
submissions/tgap_<tag>.csv (row_ids checked against tmpl20) and probs/<tag>_* (copies of the tmpl20 posteriors).
--Mh: held-clean twin, prints the held score with tmpl20 posteriors.
--ptag / --alpha_s (t26): posteriors and in-set exclusion weight of the new submission (defaults tmpl20 / 1.0 = old behaviour)."""
import os, sys, shutil
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np, pandas as pd
from pipeline import P, test_pairs
from softmask import base_mask, unl_logw, predict_soft

ap = argparse.ArgumentParser(); ap.add_argument('--M', required=True); ap.add_argument('--Mh', default=None); ap.add_argument('--tag', default='tmpl21')
ap.add_argument('--alpha_s', type=float, default=1.0, help='in-set exclusion weight for the new submission (t26: 0.8)')
ap.add_argument('--ptag', default='tmpl20', help='posterior tag (probs/<ptag>_{unl,test}_top32.npz) for the new submission')
g = ap.parse_args()
zt = np.load(P('probs', 'tmpl20_test_top32.npz')); It, Lt = zt['idx'].astype(np.int64), zt['logp'].astype(np.float64)
zn = np.load(P('probs', f'{g.ptag}_test_top32.npz')); Itn, Ltn = zn['idx'].astype(np.int64), zn['logp'].astype(np.float64)
base = base_mask(); lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
tp, _ = test_pairs()
sub = lambda M_, I_=It, L_=Lt, a_=1.0: predict_soft(M_, lu, I_, L_, tp, 1.0, alpha_s=a_, ks=8, T_s=0.0)
r20 = pd.read_csv(P('submissions', 'tgap_tmpl20.csv'))
q = sub(np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64))
print('check: tmpl20 replica vs submissions/tgap_tmpl20.csv max abs diff %.2e' % np.abs(q - r20.result.values).max(), flush=True)
p = sub(np.load(g.M).astype(np.float64), Itn, Ltn, g.alpha_s)
ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p
assert (ss.iloc[:, 0].values == r20.iloc[:, 0].values).all() and len(ss) == len(r20)
out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
for s in ('unl', 'test'):
    for ext in ('_top32.npz', '_names.csv'): shutil.copy(P('probs', f'tmpl20_{s}{ext}'), P('probs', f'{g.tag}_{s}{ext}'))
print(out, 'rows %d mean %.4f std %.4f; rms diff vs tmpl20 %.4f; max abs diff %.3f' % (len(p), p.mean(), p.std(),
      np.sqrt(np.mean((p - r20.result.values) ** 2)), np.abs(p - r20.result.values).max()))
if g.Mh:
    from t13_erran import load, run, hs
    d = load(['tmpl12']); zh = np.load(P('probs', f'{g.ptag}_unl_top32.npz'))
    d.update(Ih=zh['idx'].astype(np.int64), Lh=zh['logp'].astype(np.float64), It=Itn, Lt=Ltn)
    print(f'held ({g.ptag} posteriors, alpha_s {g.alpha_s}, held-clean twin):', hs(run(d, M=np.load(g.Mh).astype(np.float64), a_s=g.alpha_s), d['y']))
