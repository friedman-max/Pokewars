"""t20: t19 re-ranker + features from the t20 CNN (kaggle/cnn20: WRN on calibrated synthetic + real; probs/<tag>_{unl,test}_top32.npz).
Feature set 'cnn:<tag>:<cols>' per candidate: lp = CNN log prob (lognormed top-32, missing -> last - 1; clip -30..0, /5),
top = CNN top-1 is this class, rk = log1p(CNN rank) / 3 (rank 32 if missing).
  python -I t20_rerank.py check --tag cnn20e         (standalone held / val accuracy, complementarity vs tmpl19a)
  python -I t20_rerank.py screen --cfgs FILE.json    (held; deltas vs tmpl19a)
  python -I t20_rerank.py build --cfg JSON --tag tmpl20"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
from tgap_lib import lognorm
import t15_rerank as t15
import t18_rerank as t18
import t19_rerank as t19   # installs the pdense2 feature set

D3 = dict(t19.B, set=t19.B['set'] + ',pdense2:dgpm+dim+dh+dmt', l2=0.003)
TMPL19A = dict(name='tmpl19a', set='base', K=24, l2=0.003, conf=0.75, Ts=[1.0], hyb=[t19.TM18, D3, 2])
CN = {}


def cnn_src(tag, split):
    k = (tag, split)
    if k not in CN:
        from pool2 import load_sources
        (_, (I, L)), _ = load_sources([tag], split)
        CN[k] = (I.astype(np.int64), lognorm(L).astype(np.float64))
    return CN[k]


def cnn_cols(df, split, spec):
    _, tag, cs = spec.split(':'); I, L = cnn_src(tag, split)
    img = df['img'].values; cls = df['cls'].values.astype(np.int64); Ii = I[img]; hit = Ii == cls[:, None]; h = hit.any(1)
    lp = np.where(h, (hit * L[img]).sum(1), L[img, -1] - 1); rk = np.where(h, hit.argmax(1), 32)
    allc = dict(lp=np.clip(lp, -30, 0) / 5, top=(Ii[:, 0] == cls).astype(float), rk=np.log1p(rk) / 3)
    return {f'cn_{tag}_{k}': allc[k] for k in cs.split('+')}


class Ctx(t18.Ctx):
    def arrays(self, df, sets, K):
        cs = [s for s in sets if s.startswith('cnn:')]
        X, ii, cc, nm = super().arrays(df, [s for s in sets if s not in cs], K)
        if not cs: return X, ii, cc, nm
        split = 'held' if df is self.dh else 'test'; d2 = df[df['r'] < K]; cols = {}
        for s in cs: cols.update(cnn_cols(d2, split, s))
        X2, _, _ = t15.to3(d2, np.stack(list(cols.values()), 1).astype(np.float32), K)
        return np.concatenate([X, X2], 2), ii, cc, nm + list(cols)


def check(g):
    from t13_erran import load
    d = load(['tmpl12']); tl, tc = d['tl'], d['tc']; ok = tc > 0.99
    from pool2 import load_sources
    (com, (I, L)), _ = load_sources([g.tag], 'held')
    z = np.load(P('probs', 'tmpl19a_unl_top32.npz')); I9 = z['idx'].astype(np.int64)
    ds = np.load(P('kaggle', 'tgpu', 'ds', 'held.npz')); sc = np.zeros(len(tl), bool); sc[ds['ix']] = True
    c1 = I[:, 0] == tl; k1 = com[0][:, 0] == tl; t1 = I9[:, 0] == tl
    for nm_, m in (('all held conf>.99', ok), ('template scope', ok & sc)):
        print(f'{nm_} n={m.sum()}: {g.tag} top1 {c1[m].mean():.4f} top5 {(I[:, :5] == tl[:, None]).any(1)[m].mean():.4f} | committee {k1[m].mean():.4f} | tmpl19a {t1[m].mean():.4f}')
    m = ok & ~t1; print(f'tmpl19a wrong {m.sum()}: CNN right {(c1 & m).sum()}, CNN truth in top-3 {((I[:, :3] == tl[:, None]).any(1) & m).sum()}; '
                         f'tmpl19a right but CNN wrong {(ok & t1 & ~c1).sum()}; committee right on tmpl19a-wrong {(k1 & m).sum()}')
    Ln = lognorm(L); hit = I == tl[:, None]; lt = np.where(hit.any(1), (hit * Ln).sum(1), Ln[:, -1] - 1)
    print(f'CNN truth NLL (held conf>.99, floor at last-1): {-lt[ok].mean():.4f}; in scope {-lt[ok & sc].mean():.4f}')


def screen(g):
    cx = Ctx(g.nseed); cfgs = json.load(open(g.cfgs)); ref = cx.evalc(dict(TMPL19A, Ts=[0.9, 1.0, 1.1]), None)
    for c in cfgs:
        try: cx.evalc(c, ref)
        except Exception as e: import traceback; traceback.print_exc(); print('FAIL', c.get('name'), repr(e), flush=True)
    print('SCREEN_DONE', flush=True)


def build(g):
    c = json.loads(g.cfg); c.setdefault('name', g.tag); T = c['Ts'][0]; cx = Ctx(g.nseed); d = cx.d
    ref = cx.evalc(dict(TMPL19A, Ts=[T]), None); cx.evalc(c, ref)
    Ih, Lh = cx.heldpost(c, T); It_, Lt_ = cx.testpost(c, T)
    for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
        np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
    from softmask import base_mask, unl_logw, predict_soft
    M = np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64); base = base_mask()
    lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
    sub = lambda I_, L_: predict_soft(M, lu, I_, L_, d['tp'], 1.0, alpha_s=1.0, ks=8, T_s=0.0)
    ss = pd.read_csv(P('data', 'sample_submission.csv')); r19 = pd.read_csv(P('submissions', 'tgap_tmpl19a.csv'))
    I9, L9 = cx.testpost(TMPL19A, 1.0); q = sub(I9, L9)
    print('check: tmpl19a replica vs submissions/tgap_tmpl19a.csv max abs diff %.2e' % np.abs(q - r19.result.values).max())
    p = sub(It_, Lt_); ss['result'] = p; out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
    assert (ss.iloc[:, 0].values == r19.iloc[:, 0].values).all() and len(ss) == len(r19)
    print(out, 'rows %d mean %.4f std %.4f; rms diff vs tmpl19a %.4f; test top-1 changed vs tmpl19a %d' % (len(p), p.mean(), p.std(),
          np.sqrt(np.mean((p - r19.result.values) ** 2)), int((I9[:, 0] != It_[:, 0]).sum())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['check', 'screen', 'build'])
    ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl20'); ap.add_argument('--nseed', type=int, default=20)
    g = ap.parse_args(); print(vars(g), flush=True)
    {'check': check, 'screen': screen, 'build': build}[g.mode](g)
