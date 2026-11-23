"""t18: t17 re-ranker (tmpl17 settings) + calibrated-pose-prior features (src/t18_prior.py -> out/t18/prior_{held,test}.pkl).
Extra feature sets (on top of t17's): 'prior:<w>:<cols>' with cols from
  pg  = prior-adjusted template gap: fin_w - max over the image's fitted classes (clip -60..0, /10)
  dpg = pg - tg (change of the gap from adding the prior)
  lpp = log pose prior at the candidate's chosen fit (clip -30..0, /5)
'pdense:<cols>' = held t14 dense refit (out/t18/prior_dense_held.pkl, w 1): dg (dense gap w0), dgp (dense gap w1), dh (has dense).
  python -I t18_rerank.py screen --cfgs FILE.json      python -I t18_rerank.py build --cfg JSON --tag tmpl18
Ensemble: cfg key "ens": [cfg, ...] averages the members' final held / test log posteriors (prob-space mean) per T."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
from tgap_lib import lognorm
import t15_rerank as t15
import t16_rerank as t16
import t17_rerank as t17

TMPL17 = dict(name='tmpl17', set='base,pose,look,memb,resid:ex+mi+mb', K=24, l2=0.003, conf=0.75, Ts=[1.0])
PR = {}


def prior_cols(df, split, spec):
    if split not in PR:
        B = pd.read_pickle(P('out', 't18', f'prior_{split}.pkl'))
        for w in ('0', '0.5', '1'): B[f'mx_w{w}'] = B.groupby('img')[f'fin_w{w}'].transform('max')
        PR[split] = B.set_index(['img', 'cls'])
    _, w, cs = spec.split(':'); B = PR[split]
    R = B.reindex(pd.MultiIndex.from_arrays([df['img'].values, df['cls'].values])); h = df['has'].values.astype(float)
    g = lambda k, d: np.nan_to_num(R[k].values.astype(np.float64), nan=d)
    pg = np.clip(g(f'fin_w{w}', -1e9) - g(f'mx_w{w}', 0), -60, 0) / 10 * h
    tg = np.clip(df['tg'].fillna(-60).values, -60, 0) / 10 * h
    allc = dict(pg=pg, dpg=pg - tg, lpp=np.clip(g(f'lpp_w{w}', 0), -30, 0) / 5 * h)
    return {f'p{w}_{k}': allc[k] for k in cs.split('+')}


def pdense_cols(df, split, spec):
    kd = 'dense_' + split; fn = P('out', 't18', f'prior_dense_{split}.pkl')
    if kd not in PR and os.path.exists(fn):
        B = pd.read_pickle(fn)
        for w in ('0', '1'): B[f'mx_w{w}'] = B.groupby('img')[f'fin_w{w}'].transform('max')
        PR[kd] = B.set_index(['img', 'cls'])
    cs = spec.split(':')[1].split('+')
    if kd not in PR: R = pd.DataFrame(index=range(len(df)), columns=['fin_w0', 'mx_w0', 'fin_w1', 'mx_w1'], dtype=float)   # no test dense yet
    else: R = PR[kd].reindex(pd.MultiIndex.from_arrays([df['img'].values, df['cls'].values]))
    hv = ~np.isnan(R['fin_w0'].values.astype(float))
    dg = lambda w: np.clip(np.nan_to_num(R[f'fin_w{w}'].values.astype(float) - R[f'mx_w{w}'].values.astype(float), nan=0), -60, 0) / 10
    im = pd.Series(hv).groupby(df['img'].values).transform('max').values.astype(float)   # image has any dense fit
    tg = np.clip(df['tg'].fillna(-60).values, -60, 0) / 10 * df['has'].values
    allc = dict(dg=dg('0'), dgp=dg('1'), dh=hv.astype(float), dgpm=np.where(hv, dg('1'), -6.0) * im, dim=im, dmt=(dg('1') - tg) * hv)
    return {'pd_' + k: allc[k] for k in cs}


class Ctx(t17.Ctx):
    def arrays(self, df, sets, K):
        split = 'held' if df is self.dh else 'test'
        ps = [s for s in sets if s.startswith('prior') or s.startswith('pdense')]
        X, ii, cc, nm = super().arrays(df, [s for s in sets if s not in ps], K)
        if not ps: return X, ii, cc, nm
        d2 = df[df['r'] < K]; cols = {}
        for s in ps: cols.update(prior_cols(d2, split, s) if s.startswith('prior') else pdense_cols(d2, split, s))
        X2, _, _ = t15.to3(d2, np.stack(list(cols.values()), 1).astype(np.float32), K)
        return np.concatenate([X, X2], 2), ii, cc, nm + list(cols)

    def _ens(self, c, T, f):
        P_ = [f(m, T) for m in c['ens']]; I0 = P_[0][0]; n, k = I0.shape
        # union support: average probabilities over members on each image's class set (classes missing in a member get 0)
        acc = [dict() for _ in range(n)]
        for I_, L_ in P_:
            p = np.exp(lognorm(L_))
            for i in range(n):
                a = acc[i]
                for cl, pv in zip(I_[i], p[i]): a[cl] = a.get(cl, 0.0) + pv / len(P_)
        I = np.zeros_like(I0); L = np.zeros(I0.shape, np.float32)
        for i in range(n):
            it = sorted(acc[i].items(), key=lambda t: -t[1])[:k]; I[i] = [t[0] for t in it]; L[i] = np.log(np.maximum([t[1] for t in it], 1e-30))
        return I, L

    def _hyb(self, c, T, f):
        """identity-only transfer: probabilities of the new model's top-m classes come from the new model; every other class keeps the
        base model's relative shape, scaled to the remaining mass (no redistribution of the low wrong-class mass)."""
        Ib, Lb = f(c['hyb'][0], T); In, Ln = f(c['hyb'][1], T); m = c['hyb'][2]
        pb = np.exp(lognorm(Lb)); pn = np.exp(lognorm(Ln)); n, k = Ib.shape; I = Ib.copy(); L = np.zeros_like(Lb, dtype=np.float64)
        for i in range(n):
            A = {int(a): float(v) for a, v in zip(In[i, :m], pn[i, :m])}; rest = 1 - sum(A.values())
            ob = [(int(a), float(v)) for a, v in zip(Ib[i], pb[i]) if int(a) not in A]; tb = sum(v for _, v in ob)
            it = sorted(list(A.items()) + [(a, v * rest / max(tb, 1e-30)) for a, v in ob], key=lambda t: -t[1])[:k]
            I[i] = [t[0] for t in it]; L[i] = np.log(np.maximum([t[1] for t in it], 1e-30))
        return I, L.astype(np.float32)

    def heldpost(self, c, T):
        if 'ens' in c: return self._ens(c, T, super().heldpost)
        if 'hyb' in c: return self._hyb(c, T, self.heldpost)
        return super().heldpost(c, T)

    def testpost(self, c, T):
        if 'ens' in c: return self._ens(c, T, super().testpost)
        if 'hyb' in c: return self._hyb(c, T, self.testpost)
        return super().testpost(c, T)


def screen(g):
    cx = Ctx(g.nseed); cfgs = json.load(open(g.cfgs)); ref = cx.evalc(dict(TMPL17, Ts=[0.9, 1.0, 1.1]), None)
    for c in cfgs:
        try: cx.evalc(c, ref)
        except Exception as e: import traceback; traceback.print_exc(); print('FAIL', c.get('name'), repr(e), flush=True)
    print('SCREEN_DONE', flush=True)


def build(g):
    c = json.loads(g.cfg); c.setdefault('name', g.tag); T = c['Ts'][0]; cx = Ctx(g.nseed); d = cx.d
    ref = cx.evalc(dict(TMPL17, Ts=[T]), None); cx.evalc(c, ref)
    Ih, Lh = cx.heldpost(c, T); It_, Lt_ = cx.testpost(c, T)
    for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
        np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
    from softmask import base_mask, unl_logw, predict_soft
    M = np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64); base = base_mask()
    lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
    sub = lambda I_, L_: predict_soft(M, lu, I_, L_, d['tp'], 1.0, alpha_s=1.0, ks=8, T_s=0.0)
    ss = pd.read_csv(P('data', 'sample_submission.csv')); r17 = pd.read_csv(P('submissions', 'tgap_tmpl17.csv'))
    I17, L17 = cx.testpost(TMPL17, 1.0); q = sub(I17, L17)
    print('check: tmpl17 replica vs submissions/tgap_tmpl17.csv max abs diff %.2e' % np.abs(q - r17.result.values).max())
    p = sub(It_, Lt_); ss['result'] = p; out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
    assert (ss.iloc[:, 0].values == r17.iloc[:, 0].values).all() and len(ss) == len(r17)
    print(out, 'rows %d mean %.4f std %.4f; rms diff vs tmpl17 %.4f; test top-1 changed %d' % (len(p), p.mean(), p.std(),
          np.sqrt(np.mean((p - r17.result.values) ** 2)), int((I17[:, 0] != It_[:, 0]).sum())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['screen', 'build'])
    ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl18'); ap.add_argument('--nseed', type=int, default=20)
    g = ap.parse_args(); print(vars(g), flush=True)
    screen(g) if g.mode == 'screen' else build(g)
