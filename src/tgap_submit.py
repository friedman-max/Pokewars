"""Test submission with the held->test transfer correction (see tgap_held.py / tgap_lib.py).

Diagnosis: the committee's TEST posteriors are over-confident relative to its held posteriors (same images
distribution, same cnn2b profile and committee-cnn2b agreement, but at equal committee confidence the agreement with
cnn2b is much lower on test, e.g. p1 in [0.9,0.95): 0.75 test vs 0.92 held). The public-LB optimum T~1.8 was
compensating for that. Correction: quantile-map the test committee's top-1 probability onto the held committee's
distribution (per-image temperature, ranks preserved; p1_map) BEFORE pooling, then use held-tuned settings.
Held settings were tuned in the test-like environment (80k test battles added as extra in-set exclusion rows):
T 1.05, a_s 1.0 (split-half stable).

Usage: python tgap_submit.py ../submissions/OUT.csv [--T 1.05 --a_s 1.0 --matrix matrix_ens_ps2.npy --map p1]"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import argparse, numpy as np, pandas as pd
from pipeline import P, test_pairs
from softmask import base_mask, unl_logw, predict_soft
from pool2 import load_sources, combine, fmt
from tgap_lib import p1_map, gap_map

ap = argparse.ArgumentParser(); ap.add_argument('out')
ap.add_argument('--tags', default='cnn1,cnn2a,cnn2b')
ap.add_argument('--params', default=P('submissions', 'pool2_all4_T10.csv.pool2.npz'))
for k_, d in dict(T=1.05, a_s=1.0, au=1.0).items(): ap.add_argument('--' + k_, type=float, default=d)
ap.add_argument('--ks', type=int, default=8); ap.add_argument('--k', type=int, default=8)
ap.add_argument('--map', default='p1', choices=['p1', 'gap', 'none'])
ap.add_argument('--matrix', default='matrix_ens_ps2.npy')
ap.add_argument('--pseudo', default=P('out', 'softmask', 'pseudo_cc_top.npz'))
g = ap.parse_args(); tags = [t for t in g.tags.split(',') if t]

z = np.load(g.params, allow_pickle=True); prm = {k: z[k] for k in z.files if k not in ('tags', 'model')}
assert list(z['tags']) == tags and str(z['model']) == 'loglin', 'params do not match --tags'
print('pool2 loglin', ['committee'] + tags, fmt(prm), flush=True)

ts, names = load_sources(tags, 'test')
Lh = load_sources([], 'held')[0][0][1]                              # held committee = reference confidence profile
I0, L0 = ts[0]
if g.map == 'p1': L0m, s = p1_map(L0, Lh)
elif g.map == 'gap': r = Lh.astype(np.float64); L0m, s = gap_map(L0, r[:, 0] - r[:, 1])
else: L0m, s = L0, np.ones(len(L0))
print('committee per-image temperature 1/s quantiles (1,10,50,90,99%):', np.round(np.percentile(1 / s, [1, 10, 50, 90, 99]), 3))
cb = ts[tags.index('cnn2b') + 1][0][:, 0] if 'cnn2b' in tags else None
if cb is not None:
    bins = [0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.01]
    for nm, LL in [('raw', L0), ('mapped', L0m)]:
        p1 = np.exp(LL[:, 0].astype(np.float64)); d = np.digitize(p1, bins); ag = I0[:, 0] == cb
        print(f'test committee {nm:6s} agree-with-cnn2b by p1 bin:',
              ' '.join(f'[{bins[k-1]},{bins[k]}) {ag[d == k].mean():.3f}' for k in range(1, len(bins))))
ts = [(I0, L0m)] + ts[1:]
I, L = combine(ts, 'loglin', prm)
pairs, names2 = test_pairs(); assert (names == names2).all()
M = np.load(P('models', g.matrix)).astype(np.float64)
base = base_mask(); lu = unl_logw(g.pseudo, base, False, k=g.k)
p = predict_soft(M, np.where(base, 0.0, -np.inf) + g.au * lu, I, L, pairs, g.T, alpha_s=g.a_s, ks=g.ks, T_s=0.0)
ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p; ss.to_csv(g.out, index=False)
print(g.out, 'mean %.4f std %.4f' % (p.mean(), p.std()))
ref = P('submissions', 'pool2_all4_T18_m2.csv')
if os.path.exists(ref):
    q = pd.read_csv(ref).result.values
    print('vs pool2_all4_T18_m2 (public 81.57): rms diff %.4f, corr %.5f' % (np.sqrt(np.mean((p - q) ** 2)), np.corrcoef(p, q)[0, 1]))
