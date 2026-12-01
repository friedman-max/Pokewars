"""t26 A: tmpl20 re-ranker (t20 config B, Ts [1.0]) with the dense features recomputed from t14 dense + t19 dense2 + t26 dense3 fits.
Feature set 'pdense3:<cols>' = t19 'pdense2' columns from out/t26/prior_dense3_<split>.pkl (t19/t20 defaults untouched).
  python -I t26_rerank.py prior                     -> out/t26/prior_dense3_{held,test}.pkl (t18 pose prior on out/tgpu/t26_dense3 + t19 merged fits)
  python -I t26_rerank.py eval [--tag tmpl26a]      held: tmpl20 replica vs dense3 version (t20 Ctx metrics, then t19_mat-style held
                                                     score with --Mh), truth-rank changes; with --tag writes probs/<tag>_{unl,test}_top32.npz"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
from tgap_lib import lognorm
import t18_rerank as t18
import t20_rerank as t20   # installs pdense2 (t19) and the cnn feature sets

_prev = t18.pdense_cols


def pdense_cols(df, split, spec):
    if not spec.startswith('pdense3'): return _prev(df, split, spec)
    kd = 'dense_' + split; saved = t18.PR.pop(kd, None)
    B_ = pd.read_pickle(P('out', 't26', f'prior_dense3_{split}.pkl'))
    for w in ('0', '1'): B_[f'mx_w{w}'] = B_.groupby('img')[f'fin_w{w}'].transform('max')
    t18.PR[kd] = B_.set_index(['img', 'cls'])
    try: out = t19_orig(df, split, spec.replace('pdense3', 'pdense'))
    finally:
        t18.PR.pop(kd, None)
        if saved is not None: t18.PR[kd] = saved
    return {k.replace('pd_', 'pd3_'): v for k, v in out.items()}


import t19_rerank as t19
t19_orig = t19._orig
t18.pdense_cols = pdense_cols

H = 'base,pose,look,memb,resid:ex+mi+mb'
CN = ',cnn:cnn20e:lp+top+rk'
def cfgB(dn):
    inner = dict(set='base', K=24, hyb=[dict(set=H + CN, K=24, l2=0.003, conf=0.75), dict(set=H + ',prior:1:lpp' + CN, K=24, l2=0.003, conf=0.75), 2])
    return dict(name=f'B {dn}', set='base', K=24, l2=0.003, conf=0.75, Ts=[1.0],
                hyb=[inner, dict(set=H + f',{dn}:dgpm+dim+dh+dmt' + CN, K=24, l2=0.003, conf=0.75), 2])


def prior():
    import t18_prior as tp
    pr = tp.Prior()
    for split in ('held', 'test'):
        fd = sorted(glob.glob(P('out', 'tgpu', 't26_dense3', f'{split}_[0-9][0-9][0-9].npz')))
        B0 = pd.read_pickle(P('out', 't19', f'prior_dense2_{split}.pkl')); Bn = tp.best(fd, pr, deep_rule=False)
        B_ = pd.concat([B0, Bn], ignore_index=True); n0 = len(B_); B_ = B_.drop_duplicates(['img', 'cls'])
        B_.to_pickle(P('out', 't26', f'prior_dense3_{split}.pkl'))
        print('dense3', split, 'old', len(B0), 'new', len(Bn), 'merged', n0, '->', len(B_), 'images', B_['img'].nunique(), flush=True)


def rank_of(I, tl):
    h = I == tl[:, None]; return np.where(h.any(1), h.argmax(1), 99)


def evaluate(g):
    from t13_erran import run, hs
    cx = t20.Ctx(g.nseed); d = cx.d; y = d['y']
    z0 = np.load(P('probs', 'tmpl20_unl_top32.npz')); zt0 = np.load(P('probs', 'tmpl20_test_top32.npz'))
    ref = cx.evalc(cfgB('pdense2'), None)
    I0, L0 = cx.heldpost(cfgB('pdense2'), 1.0); It0, Lt0 = cx.testpost(cfgB('pdense2'), 1.0)
    print('tmpl20 replica: held idx equal %.5f max |dlogp| %.2e; test idx equal %.5f' % ((I0 == z0['idx']).mean(), np.abs(L0 - z0['logp']).max(), (It0 == zt0['idx']).mean()), flush=True)
    cx.evalc(cfgB('pdense3'), ref)
    I1, L1 = cx.heldpost(cfgB('pdense3'), 1.0); It1, Lt1 = cx.testpost(cfgB('pdense3'), 1.0)
    Mh = np.load(g.Mh).astype(np.float64); ex = lambda It, Lt: dict(d, It=It, Lt=Lt)
    p0 = run(ex(It0, Lt0), I0, L0, M=Mh); p1 = run(ex(It1, Lt1), I1, L1, M=Mh); e0, e1 = (p0 - y) ** 2, (p1 - y) ** 2; de = e1 - e0
    print(f'held with {os.path.basename(g.Mh)}: tmpl20 {hs(p0, y)}  dense3 {hs(p1, y)}  dSSE {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f})', flush=True)
    tl, ok = d['tl'], d['tc'] > 0.99; r0, r1 = rank_of(I0, tl), rank_of(I1, tl)
    import pickle
    C = pickle.load(open(P('out', 't26', 'sel_dense3_held.pkl'), 'rb'))['C']
    newt = np.array([i in C and int(tl[i]) in C[i] for i in range(len(tl))]) & ok
    print(f'held truths (conf>.99) newly dense-fitted: {newt.sum()}; rank up {(r1 < r0)[newt].sum()} down {(r1 > r0)[newt].sum()} same {(r1 == r0)[newt].sum()}')
    for i in np.where(newt)[0]: print('   img', i, 'truth', tl[i], 'rank', r0[i], '->', r1[i], 'p_truth %.3f -> %.3f' % tuple(
        float(np.exp(lognorm(L)[i][I[i] == tl[i]].sum())) if (I[i] == tl[i]).any() else 0.0 for I, L in ((I0, L0), (I1, L1))))
    print(f'all held conf>.99: rank up {(r1 < r0)[ok].sum()} down {(r1 > r0)[ok].sum()}; top-1 fixed {((r1 == 0) & (r0 > 0))[ok].sum()} broken {((r1 > 0) & (r0 == 0))[ok].sum()}')
    print(f'test top-1 changed vs tmpl20 {int((It1[:, 0] != It0[:, 0]).sum())}', flush=True)
    if g.tag:
        for nm_, I_, L_, names in (('unl', I1, L1, d['hn']), ('test', It1, Lt1, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
            np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
            pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
        print('written probs/%s_{unl,test}_top32.npz' % g.tag)
    print('EVAL_DONE', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['prior', 'eval'])
    ap.add_argument('--tag', default=None); ap.add_argument('--nseed', type=int, default=20); ap.add_argument('--Mh', default=P('out', 't25', 'nh_h10_M.npy'))
    g = ap.parse_args(); print(vars(g), flush=True)
    prior() if g.mode == 'prior' else evaluate(g)
