"""Test submission: committee + CNN tags combined with a pool2 model fit on held images (pseudo labels conf>0.99),
then the soft pair-exclusion pipeline of softmask_submit.py.
Usage: python pool2_submit.py ../submissions/OUT.csv --tags cnn1,cnn2a,cnn2b [--model loglin|stack|linear --T 1.0 --a_s 0.5]
Params are fit on ALL held images and saved next to OUT as OUT.pool2.npz; --params FILE reuses saved params instead.
Caveat: only use tags whose model did not train on test images (cnn3a trained on confident test pseudo-labels,
so held-fit weights would over-trust it on test)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import argparse, numpy as np, pandas as pd
from pipeline import P, test_pairs
from softmask import base_mask, unl_logw, predict_soft
from pool2 import load_sources, union, label_col, pseudo_truth, fit_stack, combine, fmt
ap = argparse.ArgumentParser(); ap.add_argument('out')
ap.add_argument('--tags', default='cnn1,cnn2a,cnn2b'); ap.add_argument('--model', default='loglin')
ap.add_argument('--l2', type=float, default=1e-3); ap.add_argument('--params', default=None)
for k_, d in dict(T=1.0, a_s=0.5, T_s=0.0, au=1.0).items(): ap.add_argument('--' + k_, type=float, default=d)
ap.add_argument('--ks', type=int, default=8); ap.add_argument('--k', type=int, default=8)
ap.add_argument('--matrix', default='matrix_ens_ps.npy')
ap.add_argument('--pseudo', default=P('out', 'softmask', 'pseudo_cc_top.npz'))
g = ap.parse_args(); tags = [t for t in g.tags.split(',') if t]
if g.params:
    z = np.load(g.params, allow_pickle=True); prm = {k: z[k] for k in z.files if k not in ('tags', 'model')}
    assert list(z['tags']) == tags and str(z['model']) == g.model, 'params do not match --tags/--model'
else:
    hs, hn = load_sources(tags, 'held'); cand, F, miss, dup = union(hs)
    lab, ok = pseudo_truth(hn); prm = fit_stack(F, miss, dup, label_col(cand, dup, lab), ok, g.model, l2=g.l2)
    np.savez(g.out + '.pool2.npz', tags=np.array(tags), model=g.model, **prm)
print('pool2', g.model, ['committee'] + tags, fmt(prm), flush=True)
ts, names = load_sources(tags, 'test'); I, L = combine(ts, g.model, prm)
pairs, names2 = test_pairs(); assert (names == names2).all()
M = np.load(P('models', g.matrix)).astype(np.float64)
base = base_mask(); lu = unl_logw(g.pseudo, base, False, k=g.k)
p = predict_soft(M, np.where(base, 0.0, -np.inf) + g.au * lu, I, L, pairs, g.T, alpha_s=g.a_s, ks=g.ks, T_s=g.T_s)
ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p; ss.to_csv(g.out, index=False)
print(g.out, p.mean(), p.std())
