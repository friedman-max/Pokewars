"""t17: tmpl16 re-ranker (src/t16_rerank.py, unchanged settings) + identity-level levers found in the t17 pixel study.
  python -I t17_rerank.py screen --cfgs FILE.json   (held only; dSSE vs tmpl16 by half + identity metrics vs tmpl16)
  python -I t17_rerank.py build --cfg JSON --tag tmpl17  -> probs/<tag>_*, submissions/tgap_<tag>.csv
Extra config keys on top of t16: "ra" = finizen share of the finizen / palafin-zero pooled mass on tie rows (tmpl14 tie split used 0.5;
labeled images give p(shared mask | finizen) 154/157 vs p(shared mask | palafin) 87/157 -> 0.64)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
from tgap_lib import lognorm
import t15_rerank as t15
import t16_rerank as t16

TMPL16 = dict(name='tmpl16', set='base,pose,look,memb', K=24, l2=0.003, conf=0.75, Ts=[1.0])
EXTRA = ('ra',)


def strip(c): return {k: v for k, v in c.items() if k not in EXTRA}


RES = {}


def resid_cols(df, split):
    """t17_resid features merged onto the candidate rows (0 where the candidate has no template fit)."""
    if split not in RES: RES[split] = pd.read_pickle(P('out', 't17', f'resid_{split}.pkl')).set_index(['img', 'cls'])
    R = RES[split].reindex(pd.MultiIndex.from_arrays([df['img'].values, df['cls'].values])); h = df['has'].values.astype(float)
    f = lambda k: np.nan_to_num(R[k].values.astype(np.float64), nan=0.0) * h
    ex, mi, mb, bd = f('extra'), f('miss'), f('missb'), f('bnd')
    return dict(r_ex=np.log1p(ex), r_mi=np.log1p(mi), r_mb=np.log1p(np.maximum(mb, 0)), r_bd=np.log(np.maximum(bd, 0.1)) * h)


class Ctx(t16.Ctx):
    def arrays(self, df, sets, K):
        split = 'held' if df is self.dh else 'test'; df = df[df['r'] < K]; X, nm = t16.design(df, [s for s in sets if not s.startswith('resid')])
        rs = [s for s in sets if s.startswith('resid')]
        if rs:   # 'resid' = all four; 'resid:ex+bd' = a subset (ex, mi, mb, bd)
            cols = resid_cols(df, split); keep = rs[0].split(':')[1].split('+') if ':' in rs[0] else ['ex', 'mi', 'mb', 'bd']
            cols = {k: v for k, v in cols.items() if k[2:] in keep}; X = np.concatenate([X, np.stack(list(cols.values()), 1).astype(np.float32)], 1); nm = nm + list(cols)
        X, ii, cc = t15.to3(df, X, K); return X, ii, cc, nm

    def heldpost(self, c, T):
        S, ii, cc, _ = self.scores(strip(c)); d = self.d
        Ih, Lh = t15.apply(d['Ih'], d['Lh'], ii, cc, S, T); Ih, Lh, _ = self.tie_eq(Ih, Lh, self.TZ['held'], c.get('ra', 0.5)); return Ih, Lh

    def testpost(self, c, T):
        c0 = strip(c); key = 'T' + json.dumps({k: c0[k] for k in sorted(c0) if k not in ('name', 'Ts')}, sort_keys=True)
        if key not in self.cache: self.cache[key] = t16.test_scores(self, c0, quiet=True)
        St, it, ct = self.cache[key]; d = self.d
        It, Lt = t15.apply(d['It'], d['Lt'], it, ct, St, T); It, Lt, _ = self.tie_eq(It, Lt, self.TZ['test'], c.get('ra', 0.5)); return It, Lt

    def ident(self, Ih, Lh):
        """per held image with pseudo conf > 0.99: truth log prob (floor -14) and top-1 hit."""
        d = self.d; L = lognorm(Lh); hh = Ih == d['tl'][:, None]; v = d['tc'] > 0.99
        lp = np.where(hh.any(1), (hh * L).sum(1), -14.0); return v, lp, Ih[:, 0] == d['tl']

    def evalc(self, c, ref):
        """ref = dict(T -> (sq err per row, top1 per image, logp per image)) of tmpl16."""
        d = self.d; y = d['y']; out = {}
        for T in c.get('Ts', [1.0]):
            Ih, Lh = self.heldpost(c, T); It, Lt = self.testpost(c, T)
            p = self.run(dict(d, It=It, Lt=Lt), Ih, Lh); e = (p - y) ** 2; v, lp, t1 = self.ident(Ih, Lh)
            r = f'{c["name"]:30s} T{T}: held {np.sqrt(e.mean()):.4f} ({np.sqrt(e[0::2].mean()):.4f}/{np.sqrt(e[1::2].mean()):.4f})'
            r += f' nll {-lp[v].mean():.4f} top1 {t1[v].mean():.4f}'
            if ref is not None and T in ref:
                e0, t10, lp0 = ref[T]; de = e - e0
                r += f' | d16 {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f}) dnll {-(lp - lp0)[v].mean():+.4f}'
                r += f' fixed {int((t1 & ~t10)[v].sum())} broken {int((~t1 & t10)[v].sum())}'
            print(r, flush=True); out[T] = (e, t1, lp)
        return out


def screen(g):
    cx = Ctx(g.nseed); cfgs = json.load(open(g.cfgs)); ref = cx.evalc(dict(TMPL16, Ts=[0.9, 1.0, 1.1]), None)
    print('tie rows held', len(cx.TZ['held']), 'test', len(cx.TZ['test']), flush=True)
    for c in cfgs:
        try: cx.evalc(c, ref)
        except Exception as e: print('FAIL', c.get('name'), repr(e), flush=True)
    print('SCREEN_DONE', flush=True)


def build(g):
    c = json.loads(g.cfg); c.setdefault('name', g.tag); T = c['Ts'][0]; cx = Ctx(g.nseed); d = cx.d
    ref = cx.evalc(dict(TMPL16, Ts=[T]), None); cx.evalc(c, ref)
    Ih, Lh = cx.heldpost(c, T); t16.test_scores(cx, strip(c)); It_, Lt_ = cx.testpost(c, T)
    for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
        np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
    from softmask import base_mask, unl_logw, predict_soft
    M = np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64); base = base_mask()
    lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
    sub = lambda I_, L_: predict_soft(M, lu, I_, L_, d['tp'], 1.0, alpha_s=1.0, ks=8, T_s=0.0)
    ss = pd.read_csv(P('data', 'sample_submission.csv')); r16 = pd.read_csv(P('submissions', 'tgap_tmpl16.csv'))
    q = sub(*cx.testpost(TMPL16, 1.0))
    print('check: tmpl16 replica vs submissions/tgap_tmpl16.csv max abs diff %.2e' % np.abs(q - r16.result.values).max())
    p = sub(It_, Lt_); ss['result'] = p; out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
    assert (ss.iloc[:, 0].values == r16.iloc[:, 0].values).all() and len(ss) == len(r16)
    t1a, t1b = cx.testpost(TMPL16, 1.0)[0][:, 0], It_[:, 0]
    print(out, 'rows %d mean %.4f std %.4f; rms diff vs tmpl16 %.4f; test top-1 changed %d' % (len(p), p.mean(), p.std(),
          np.sqrt(np.mean((p - r16.result.values) ** 2)), int((t1a != t1b).sum())))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['screen', 'build'])
    ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl17'); ap.add_argument('--nseed', type=int, default=20)
    g = ap.parse_args(); print(vars(g), flush=True)
    screen(g) if g.mode == 'screen' else build(g)
