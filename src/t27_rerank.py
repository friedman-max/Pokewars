"""t27: copy of the t20 re-ranker (tmpl20 config B) + the lab-trained template-side scorer (src/t27_lab.py; out/t27/tsc_<m>_{held,test}.pkl).
Feature set 'tsc:<m>:<cols>' per candidate (0 / floor where the candidate has no template fit), m e.g. mlp_m10, lin_raw:
  tp = scorer log prob over ALL the image's fitted classes (the lab training softmax), clip -30..0, /5   (missing -> -30 / 5)
  td = scorer logit minus the max over the image's re-ranked fitted candidates, clip -20..0, /5          (missing -> -20 / 5)
  tq = tp clipped at -8 (only near-top candidates are distinguished; the wrong-mass tail stays flat)
  tt = 1 if the candidate has the image's top scorer logit among the candidates;  tr = log1p(rank among candidates) / 3
The scorer uses only template-side inputs (no committee / CNN probabilities). src/t20_rerank.py is unchanged.
  python -I t27_rerank.py screen --cfgs FILE.json [--Ts 1.0]   (held, 20 fold seeds; deltas vs tmpl20)
  python -I t27_rerank.py build --cfg JSON --tag tmpl27        (posteriors probs/<tag>_{unl,test}_top32.npz; submission via t21_build.py)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
import t15_rerank as t15
import t20_rerank as t20

TMPL20 = dict(json.load(open(P('out', 't20', 's1.json')))[1], name='tmpl20', Ts=[1.0])
TS = {}


def tsc_src(m, split):
    k = (m, split)
    if k not in TS:
        D = pd.read_pickle(P('out', 't27', f'tsc_{m}_{split}.pkl'))
        tl = D.tl.values; g = D.img.values; mx = pd.Series(tl).groupby(g).transform('max').values
        lse = np.log(pd.Series(np.exp(tl - mx)).groupby(g).transform('sum').values) + mx
        D['lp'] = tl - lse; TS[k] = D.set_index(['img', 'cls'])
    return TS[k]


def tsc_cols(df, split, spec):
    _, m, cs = spec.split(':'); D = tsc_src(m, split)
    R = D.reindex(pd.MultiIndex.from_arrays([df['img'].values, df['cls'].values]))
    h = df['has'].values.astype(bool) & ~np.isnan(R['tl'].values); v = np.where(h, R['tl'].values, np.nan); img = df['img'].values
    mx = pd.Series(v).groupby(img).transform('max').values
    rk = pd.Series(np.where(h, -v, np.inf)).groupby(img).rank(method='first').values - 1
    allc = dict(tp=np.where(h, np.clip(np.nan_to_num(R['lp'].values, nan=-30), -30, 0), -30.0) / 5,
                td=np.where(h, np.clip(v - mx, -20, 0), -20.0) / 5, tt=(h & (v >= mx)).astype(float),
                tr=np.where(h, np.log1p(rk), np.log1p(32)) / 3,
                tq=np.where(h, np.clip(np.nan_to_num(R['lp'].values, nan=-8), -8, 0), -8.0) / 5)
    return {f'ts_{m}_{c}': allc[c] for c in cs.split('+')}


class Ctx(t20.Ctx):
    def arrays(self, df, sets, K):
        ts_ = [s for s in sets if s.startswith('tsc:')]
        X, ii, cc, nm = super().arrays(df, [s for s in sets if s not in ts_], K)
        if not ts_: return X, ii, cc, nm
        split = 'held' if df is self.dh else 'test'; d2 = df[df['r'] < K]; cols = {}
        for s in ts_: cols.update(tsc_cols(d2, split, s))
        X2, _, _ = t15.to3(d2, np.stack(list(cols.values()), 1).astype(np.float32), K)
        return np.concatenate([X, X2], 2), ii, cc, nm + list(cols)


def add_set(c, extra, where):
    """copy of cfg c with `extra` appended to the leaf feature sets selected by where ('all' | 'dense' | 'tm')."""
    c = json.loads(json.dumps(c))
    def rec(n):
        if 'hyb' in n:
            for ch in n['hyb'][:2]: rec(ch)
        else:
            dense = 'pdense2' in n['set']
            if where == 'all' or (where == 'dense' and dense) or (where == 'tm' and not dense): n['set'] = n['set'] + ',' + extra
    rec(c); return c


def strip_set(c, drop):
    """copy of cfg c with feature sets in `drop` removed from every leaf (e.g. replace hand-built template features)."""
    c = json.loads(json.dumps(c))
    def rec(n):
        if 'hyb' in n:
            for ch in n['hyb'][:2]: rec(ch)
        else: n['set'] = ','.join(s for s in n['set'].split(',') if s not in drop)
    rec(c); return c


def expand(c):
    """{"add": set, "where": .., "drop": [sets], "wrap": m, "l2": x} -> tmpl20 config with the set added to leaves;
    wrap m -> hyb[tmpl20, that, m] (identity-only transfer of the new model's top-m classes)."""
    if 'add' not in c: return c
    new = add_set(TMPL20, c['add'], c.get('where', 'all'))
    if c.get('drop'): new = strip_set(new, c['drop'])
    if c.get('wrap'): new = dict(set='base', K=24, hyb=[{k: v for k, v in TMPL20.items() if k not in ('name', 'Ts')}, {k: v for k, v in new.items() if k not in ('name', 'Ts')}, c['wrap']])
    return dict(new, name=c['name'], Ts=c.get('Ts', [1.0]))


def screen(g):
    cx = Ctx(g.nseed); Ts = [float(t) for t in g.Ts.split(',')]; ref = cx.evalc(dict(TMPL20, Ts=Ts), None); cfgs = json.load(open(g.cfgs))
    for c in cfgs:
        c = expand(dict(c, Ts=c.get('Ts', Ts)))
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
    ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl27'); ap.add_argument('--nseed', type=int, default=20)
    ap.add_argument('--Ts', default='1.0')
    g = ap.parse_args(); print(vars(g), flush=True)
    {'screen': screen, 'build': build}[g.mode](g)
