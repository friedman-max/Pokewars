"""t24: t20 re-ranker + the learned candidate-verification net (src/t24_vnet.py; out/t24/vnet_<tag>_{held,test}.pkl).
Feature set 'vnet:<tag>:<cols>' per candidate (0 where the candidate has no template fit; net logits are only defined up to a
per-image constant, so all columns are relative within the image's re-ranked candidates):
  vd = clip(vl - max over the image's fitted candidates, -20, 0) / 5   (missing -> -20 / 5)
  vr = log1p(rank of vl among the image's fitted candidates) / 3        (missing -> log1p(32) / 3)
  vt = 1 if the candidate has the image's top net logit
  python -I t24_rerank.py screen --cfgs FILE.json    (held, 20 fold seeds; deltas vs tmpl20's re-ranker config B)
  python -I t24_rerank.py build --cfg JSON --tag tmpl24p   (posteriors probs/<tag>_*; submission via t24_build.py)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
import t15_rerank as t15
import t20_rerank as t20

TMPL20 = dict(json.load(open(P('out', 't20', 's1.json')))[1], name='tmpl20', Ts=[1.0])
VN = {}


def vnet_cols(df, split, spec):
    _, tag, cs = spec.split(':'); k = (tag, split)
    if k not in VN: VN[k] = pd.read_pickle(P('out', 't24', f'vnet_{tag}_{split}.pkl')).set_index(['img', 'cls'])['vl']
    v = VN[k].reindex(pd.MultiIndex.from_arrays([df['img'].values, df['cls'].values])).values.astype(np.float64)
    v = np.where(df['has'].values.astype(bool), v, np.nan); img = df['img'].values
    mx = pd.Series(v).groupby(img).transform('max').values; h = ~np.isnan(v)
    rk = pd.Series(np.where(h, -v, np.inf)).groupby(img).rank(method='first').values - 1
    allc = dict(vd=np.where(h, np.clip(v - mx, -20, 0), -20.0) / 5, vr=np.where(h, np.log1p(rk), np.log1p(32)) / 3,
                vt=(h & (v >= mx)).astype(float))
    return {f'vn_{tag}_{c}': allc[c] for c in cs.split('+')}


class Ctx(t20.Ctx):
    def arrays(self, df, sets, K):
        vs = [s for s in sets if s.startswith('vnet:')]
        X, ii, cc, nm = super().arrays(df, [s for s in sets if s not in vs], K)
        if not vs: return X, ii, cc, nm
        split = 'held' if df is self.dh else 'test'; d2 = df[df['r'] < K]; cols = {}
        for s in vs: cols.update(vnet_cols(d2, split, s))
        X2, _, _ = t15.to3(d2, np.stack(list(cols.values()), 1).astype(np.float32), K)
        return np.concatenate([X, X2], 2), ii, cc, nm + list(cols)


def add_set(c, extra, where):
    """copy of cfg c with `extra` appended to the leaf feature sets selected by where ('all' | 'dense' | 'tm')."""
    c = json.loads(json.dumps(c))
    def rec(n, path):
        if 'hyb' in n:
            for i, ch in enumerate(n['hyb'][:2]): rec(ch, path + [i])
        else:
            dense = 'pdense2' in n['set']
            if where == 'all' or (where == 'dense' and dense) or (where == 'tm' and not dense): n['set'] = n['set'] + ',' + extra
    rec(c, []); return c


def expand(c):
    """cfg shorthand: {"add": set, "where": ..} = tmpl20 config with the set added to leaves; "wrap": m -> hyb[tmpl20, that, m]
    (identity-only transfer of the new model's top-m classes, t18 _hyb)."""
    if 'add' not in c: return c
    new = add_set(TMPL20, c['add'], c.get('where', 'all'))
    if c.get('wrap'): new = dict(set='base', K=24, hyb=[{k: v for k, v in TMPL20.items() if k not in ('name', 'Ts')}, {k: v for k, v in new.items() if k not in ('name', 'Ts')}, c['wrap']])
    return dict(new, name=c['name'], Ts=c.get('Ts', [1.0]))


def screen(g):
    cx = Ctx(g.nseed); ref = cx.evalc(dict(TMPL20, Ts=[float(t) for t in g.Ts.split(',')]), None); cfgs = json.load(open(g.cfgs))
    for c in cfgs:
        c = expand(c)
        try: cx.evalc(c, ref)
        except Exception as e: import traceback; traceback.print_exc(); print('FAIL', c.get('name'), repr(e), flush=True)
    print('SCREEN_DONE', flush=True)


def build(g):
    c = expand(json.loads(g.cfg))
    T = c['Ts'][0]; cx = Ctx(g.nseed); d = cx.d
    ref = cx.evalc(dict(TMPL20, Ts=[T]), None); cx.evalc(c, ref)
    Ih, Lh = cx.heldpost(c, T); It_, Lt_ = cx.testpost(c, T)
    I0, _ = cx.testpost(TMPL20, T); z20 = np.load(P('probs', 'tmpl20_test_top32.npz'))
    print('tmpl20 replica test top-1 agreement with probs/tmpl20: %.6f' % (I0[:, 0] == z20['idx'][:, 0]).mean())
    for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
        np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
    print('test top-1 changed vs tmpl20 replica %d' % int((I0[:, 0] != It_[:, 0]).sum()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['screen', 'build'])
    ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl24p'); ap.add_argument('--nseed', type=int, default=20)
    ap.add_argument('--Ts', default='1.0')
    g = ap.parse_args(); print(vars(g), flush=True)
    {'screen': screen, 'build': build}[g.mode](g)
