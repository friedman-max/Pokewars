"""Test submission with soft pair exclusion (test-side equivalent of softmask_held.py).
Needs out/softmask/pseudo_cc_top.npz (python softpseudo.py --out ../out/softmask/pseudo_cc_top.npz).
Usage: python softmask_submit.py ../submissions/OUT.csv [--wc 0.85 --T 0.65 --a_s 2 --T_s 1.5 --ks 8 --k 8 --au 1 --cnn cnn2a --matrix matrix_ens_ps.npy]"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import argparse, numpy as np, pandas as pd
from pipeline import *
from softmask import *
ap = argparse.ArgumentParser(); ap.add_argument('out')
for k_, d in dict(wc=0.85, T=0.65, a_s=2.0, T_s=1.5, au=1.0, floor=0.0).items(): ap.add_argument('--' + k_, type=float, default=d)
ap.add_argument('--ks', type=int, default=8); ap.add_argument('--k', type=int, default=8)
ap.add_argument('--tc', type=float, default=1.0)  # committee-only temperature on test (test committee is overconfident vs held)
ap.add_argument('--cnn', default='cnn2a'); ap.add_argument('--matrix', default='matrix_ens_ps.npy')
ap.add_argument('--pseudo', default=P('out', 'softmask', 'pseudo_cc_top.npz'))
g = ap.parse_args()
M = np.load(P('models', g.matrix)).astype(np.float64)
pairs, names = test_pairs()
I, L = load_topk(P('probs', 'committee_test_top32.npz')); L = L / g.tc
if g.cnn:
    assert (pd.read_csv(P('probs', f'{g.cnn}_test_names.csv')).iloc[:, 0].values == names).all()
    CI, CL = load_topk(P('probs', f'{g.cnn}_test_top32.npz')); I, L = fast_pool([(I, L), (CI, CL)], [g.wc, 1 - g.wc])
base = base_mask(); lu = unl_logw(g.pseudo, base, False, k=g.k)
p = predict_soft(M, np.where(base, 0.0, -np.inf) + g.au * lu, I, L, pairs, g.T, alpha_s=g.a_s, ks=g.ks, T_s=g.T_s, floor=g.floor)
ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p; ss.to_csv(g.out, index=False)
print(g.out, p.mean(), p.std())
