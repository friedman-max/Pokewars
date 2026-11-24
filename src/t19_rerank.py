"""t19: t18 re-ranker + the widened dense refit (t14/t18 dense fits + t19 dense2 fits, out/t19/prior_dense2_{held,test}.pkl).
Feature set 'pdense2:<cols>' = t18 'pdense' columns computed from the merged dense fits (same cols: dg dgp dh dgpm dim dmt).
  python -I t19_rerank.py prior                      -> out/t19/prior_dense2_{held,test}.pkl (t18 pose prior, best fit per (image, class))
  python -I t19_rerank.py screen --cfgs FILE.json    (held; deltas vs tmpl18d)
  python -I t19_rerank.py build --cfg JSON --tag tmpl19"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, json, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
import t18_rerank as t18

B = dict(set='base,pose,look,memb,resid:ex+mi+mb', K=24, l2=0.003, conf=0.75)
L = dict(B, set=B['set'] + ',prior:1:lpp')
TM18 = dict(set='base', K=24, hyb=[B, L, 2])
D18 = dict(B, set=B['set'] + ',pdense:dgpm+dim+dh+dmt')
TMPL18D = dict(name='tmpl18d', set='base', K=24, l2=0.003, conf=0.75, Ts=[1.0], hyb=[TM18, D18, 1])

_orig = t18.pdense_cols


def pdense_cols(df, split, spec):
    if not spec.startswith('pdense2'): return _orig(df, split, spec)
    kd = 'dense_' + split
    saved = t18.PR.pop(kd, None)
    fn = P('out', 't19', f'prior_dense2_{split}.pkl'); B_ = pd.read_pickle(fn)
    for w in ('0', '1'): B_[f'mx_w{w}'] = B_.groupby('img')[f'fin_w{w}'].transform('max')
    t18.PR[kd] = B_.set_index(['img', 'cls'])
    try: out = _orig(df, split, spec.replace('pdense2', 'pdense'))
    finally:
        t18.PR.pop(kd, None)
        if saved is not None: t18.PR[kd] = saved
    return {k.replace('pd_', 'pd2_'): v for k, v in out.items()}


t18.pdense_cols = pdense_cols
def prior():
    import t18_prior as tp
    pr = tp.Prior()
    for split in ('held', 'test'):
        fd = sorted(glob.glob(P('out', 'tgpu', 't14_dense', f'{split}_[0-9][0-9][0-9].npz'))) + sorted(glob.glob(P('out', 'tgpu', 't19_dense2', f'{split}_[0-9][0-9][0-9].npz')))
        B_ = tp.best(fd, pr, deep_rule=False); n0 = len(B_); B_ = B_.drop_duplicates(['img', 'cls'])
        B_.to_pickle(P('out', 't19', f'prior_dense2_{split}.pkl')); print('dense2', split, n0, len(B_), 'images', B_['img'].nunique(), flush=True)


def screen(g):
    cx = t18.Ctx(g.nseed); cfgs = json.load(open(g.cfgs)); ref = cx.evalc(dict(TMPL18D, Ts=[0.9, 1.0, 1.1]), None)
    for c in cfgs:
        try: cx.evalc(c, ref)
        except Exception as e: import traceback; traceback.print_exc(); print('FAIL', c.get('name'), repr(e), flush=True)
    print('SCREEN_DONE', flush=True)


def build(g):
    c = json.loads(g.cfg); c.setdefault('name', g.tag); T = c['Ts'][0]; cx = t18.Ctx(g.nseed); d = cx.d
    ref = cx.evalc(dict(TMPL18D, Ts=[T]), None); cx.evalc(c, ref)
    Ih, Lh = cx.heldpost(c, T); It_, Lt_ = cx.testpost(c, T)
    for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
        np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
    from softmask import base_mask, unl_logw, predict_soft
    M = np.load(g.matrix or P('models', 'matrix_ens_ps3.npy')).astype(np.float64); base = base_mask()
    M0 = np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64)
    lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
    sub = lambda I_, L_, M_: predict_soft(M_, lu, I_, L_, d['tp'], 1.0, alpha_s=1.0, ks=8, T_s=0.0)
    ss = pd.read_csv(P('data', 'sample_submission.csv')); r18 = pd.read_csv(P('submissions', 'tgap_tmpl18d.csv'))
    I8, L8 = cx.testpost(TMPL18D, 1.0); q = sub(I8, L8, M0)
    print('check: tmpl18d replica vs submissions/tgap_tmpl18d.csv max abs diff %.2e' % np.abs(q - r18.result.values).max())
    p = sub(It_, Lt_, M); ss['result'] = p; out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
    assert (ss.iloc[:, 0].values == r18.iloc[:, 0].values).all() and len(ss) == len(r18)
    print(out, 'rows %d mean %.4f std %.4f; rms diff vs tmpl18d %.4f; test top-1 changed vs tmpl18d %d' % (len(p), p.mean(), p.std(),
          np.sqrt(np.mean((p - r18.result.values) ** 2)), int((I8[:, 0] != It_[:, 0]).sum())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['prior', 'screen', 'build'])
    ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl19'); ap.add_argument('--nseed', type=int, default=20)
    ap.add_argument('--matrix', default=None, help='test-side matrix for the submission (default models/matrix_ens_ps3.npy)')
    g = ap.parse_args(); print(vars(g), flush=True)
    {'prior': lambda g: prior(), 'screen': screen, 'build': build}[g.mode](g)
