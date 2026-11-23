"""t16: tuning / extension study of the t15 re-ranker (src/t15_rerank.py).
  python -I t16_rerank.py feats [--K 24]   -> out/t16/feat_{held,test}.pkl (t15 features at K 24 + member / variant extras)
  python -I t16_rerank.py screen --cfgs FILE.json   (held only, many configs in one process; prints dSSE vs tmpl15 and tmpl14)
  python -I t16_rerank.py build --cfg JSON --tag tmpl16  -> probs/<tag>_*, submissions/tgap_<tag>.csv
A config: {"name", "set": "base,pose,look", "K": 12, "l2": 0.003, "conf": 0.9, "wmode": "hard"|"soft"|"pow:a", "Ts": [1.0, 1.1],
           "blend": [[cfgA, wA], [cfgB, wB]] (score-level blend of sub-configs)}."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, glob, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipeline import P
from tgap_lib import lognorm
import t15_rerank as t15

torch.set_num_threads(1)
OUT = P('out', 't16'); os.makedirs(OUT, exist_ok=True)
MEMB = ['cnn1', 'cnn2a', 'cnn2b', 'cnn3a', 'cnn4a', 'cnn4b', 'cnn6a', 'cnn7a', 'knn2b']


def variant_gap(split):
    """per (ix, cls): best score of the best variant minus best score of the second-best variant (same scoring as t15.fits)."""
    import t14_score as ts, tmpl7_eval as t7
    vpv = ts.vpen('old'); o = t7.parse_pen('as_=200'); R = []
    for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o)
        df = pd.DataFrame({'ix': z['ix'][z['img']], 'cls': z['cls'], 'v': z['S'][:, 0].astype(np.int64), 's': s})
        b = df.groupby(['ix', 'cls', 'v'])['s'].max().reset_index().sort_values(['ix', 'cls', 's'], ascending=[True, True, False])
        b['k'] = b.groupby(['ix', 'cls']).cumcount(); b1 = b[b.k == 0].set_index(['ix', 'cls'])['s']; b2 = b[b.k == 1].set_index(['ix', 'cls'])['s']
        g = (b2.reindex(b1.index) - b1).fillna(-50).clip(-50, 0); R.append(g.rename('vg').reset_index())
    return pd.concat(R)


def build_feats(K):
    t15.OUT = OUT; t15.build_feats(K)
    from pool2 import load_sources
    for split in ('held', 'test'):
        df = pd.read_pickle(os.path.join(OUT, f'feat_{split}.pkl'))
        srcs, _ = load_sources(MEMB, split); srcs = srcs[1:]
        img = df['img'].values; cls = df['cls'].values.astype(np.int64); M = np.full((len(df), len(srcs)), np.nan, np.float32)
        top1 = np.zeros((len(df), len(srcs)), bool)
        for s, (I, L) in enumerate(srcs):
            L = lognorm(L); I = I.astype(np.int64); Ii = I[img]; hit = Ii == cls[:, None]
            M[:, s] = np.where(hit.any(1), (hit * L[img]).sum(1), L[img, -1] - 1); top1[:, s] = Ii[:, 0] == cls
        df['m_mean'] = M.mean(1); df['m_std'] = M.std(1); df['m_max'] = M.max(1); df['m_min'] = M.min(1); df['m_top'] = top1.mean(1)
        vg = variant_gap(split).rename(columns={'ix': 'img'})
        df = df.merge(vg, on=['img', 'cls'], how='left'); df = df.sort_values(['img', 'r']).reset_index(drop=True)
        df.to_pickle(os.path.join(OUT, f'feat_{split}.pkl')); print(split, 'extras done', df['vg'].notna().mean().round(3), flush=True)


def design(df, sets):
    X, nm = t15.design(df, [s for s in sets if s not in ('memb', 'var', 'vote')])
    cols = {}
    if 'memb' in sets:
        mm = df['m_mean'].values; cols.update(m_mean=mm, m_std=df['m_std'].values, m_min=df['m_min'].values, m_top=df['m_top'].values)
    if 'vote' in sets: cols.update(m_top=df['m_top'].values)
    if 'var' in sets:
        h = df['has'].values.astype(float); vg = np.nan_to_num(df['vg'].values, nan=-50) / 10
        cols.update(vg=vg * h, vgc=np.maximum(vg, -1) * h)
    if cols: X = np.concatenate([X, np.stack([np.asarray(v, np.float64) for v in cols.values()], 1).astype(np.float32)], 1); nm = nm + list(cols)
    return X, nm


def fitw(X, y, wt, l2, steps=300):
    n, K, f = X.shape; Xt = torch.tensor(X); yt = torch.tensor(y); wt = torch.tensor(wt / wt.mean(), dtype=torch.float32)
    mu = Xt.reshape(-1, f).mean(0); sd = Xt.reshape(-1, f).std(0) + 1e-3; mu[0] = 0; sd[0] = 1; Z = (Xt - mu) / sd
    w = torch.zeros(f); w[0] = 1.0; w.requires_grad_(True)
    opt = torch.optim.LBFGS([w], max_iter=steps, line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(); L = -(wt * torch.log_softmax(Z @ w, 1).gather(1, yt[:, None])[:, 0]).mean()
        R = l2 * ((w[1:] ** 2).sum() + (w[0] - 1) ** 2); (L + R).backward(); return L + R
    opt.step(loss)
    def pred(Xn):
        with torch.no_grad(): return ((torch.tensor(Xn) - mu) / sd @ w).numpy()
    pred.w = w.detach().numpy(); return pred


class Ctx:
    def __init__(self, nseed=20, folds=5):
        from t13_erran import load
        from t14_score import tie_eq
        self.tie_eq = tie_eq
        self.d = d = load(['tmpl14']); self.TZ = np.load(P('out', 't14', 'tie_tmpl14.npz'))
        self.dh, self.dt = t15.load_df('held') if False else pd.read_pickle(os.path.join(OUT, 'feat_held.pkl')), None
        self.Kmax = int(self.dh['r'].max()) + 1; self.nseed = nseed; self.folds = folds
        self.comp = t15.components(d['pl'], len(d['hn'])); self.cache = {}
        from t13_erran import run; self.run = run
        Ih, Lh, _ = tie_eq(d['Ih'], d['Lh'], self.TZ['held'], 0.5); It, Lt, _ = tie_eq(d['It'], d['Lt'], self.TZ['test'], 0.5)
        self.p14 = run(dict(d, It=It, Lt=Lt), Ih, Lh); self.e14 = (self.p14 - d['y']) ** 2

    def test_df(self):
        if self.dt is None: self.dt = pd.read_pickle(os.path.join(OUT, 'feat_test.pkl'))
        return self.dt

    def arrays(self, df, sets, K):
        df = df[df['r'] < K]; X, nm = design(df, sets); X, ii, cc = t15.to3(df, X, K); return X, ii, cc, nm

    def weights(self, c, tc):
        wm = c.get('wmode', 'hard'); conf = c.get('conf', 0.9)
        if wm == 'hard': return (tc > conf).astype(np.float64)
        if wm == 'soft': return np.clip((tc - conf) / (1 - conf), 0, 1)   # linear ramp from conf to 1
        if wm.startswith('pow'): return np.where(tc > conf, tc ** float(wm.split(':')[1]), 0.0)
        raise ValueError(wm)

    def scores(self, c):
        """held OOF scores (n_img, K) averaged over nseed fold seeds; also returns ii, cc and the all-held model."""
        key = json.dumps({k: c[k] for k in sorted(c) if k not in ('name', 'Ts')}, sort_keys=True)
        if key in self.cache: return self.cache[key]
        d = self.d; K = c.get('K', 12)
        if 'blend' in c:
            parts = [(self.scores(sc), wb) for sc, wb in c['blend']]; ii, cc = parts[0][0][1], parts[0][0][2]
            S = sum(wb * p[0] for p, wb in parts); r = (S, ii, cc, None); self.cache[key] = r; return r
        X, ii, cc, nm = self.arrays(self.dh, c['set'].split(','), K)
        tl, tc = d['tl'][ii], d['tc'][ii]; hit = cc == tl[:, None]; yy = hit.argmax(1)
        wt = self.weights(c, tc) * hit.any(1); ok = wt > 0; cu = np.unique(self.comp); S = np.zeros(X.shape[:2])
        for sd in range(c.get('seed', 0), c.get('seed', 0) + self.nseed):
            rng = np.random.RandomState(sd); fm = dict(zip(cu, rng.randint(0, self.folds, len(cu)))); fold = np.array([fm[self.comp[i]] for i in ii])
            for k in range(self.folds):
                tr = ok & (fold != k); m = fitw(X[tr], yy[tr], wt[tr], c['l2']); S[fold == k] += m(X[fold == k]) / self.nseed
        r = (S, ii, cc, nm); self.cache[key] = r; return r

    def heldpost(self, c, T):
        S, ii, cc, _ = self.scores(c); d = self.d
        Ih, Lh = t15.apply(d['Ih'], d['Lh'], ii, cc, S, T); Ih, Lh, _ = self.tie_eq(Ih, Lh, self.TZ['held'], 0.5); return Ih, Lh

    def testpost(self, c, T):
        key = 'T' + json.dumps({k: c[k] for k in sorted(c) if k not in ('name', 'Ts')}, sort_keys=True)
        if key not in self.cache: self.cache[key] = test_scores(self, c, quiet=True)
        St, it, ct = self.cache[key]; d = self.d
        It, Lt = t15.apply(d['It'], d['Lt'], it, ct, St, T); It, Lt, _ = self.tie_eq(It, Lt, self.TZ['test'], 0.5); return It, Lt

    def evalc(self, c, ref=None):
        d = self.d; y = d['y']; out = {}
        for T in c.get('Ts', [1.0, 1.1]):
            Ih, Lh = self.heldpost(c, T)
            It, Lt = self.testpost(c, T)
            p = self.run(dict(d, It=It, Lt=Lt), Ih, Lh); de = (p - y) ** 2 - self.e14
            S, ii, cc, _ = self.scores(c); tl = d['tl'][ii]; top = cc[np.arange(len(cc)), S.argmax(1)] == tl
            r = f'{c["name"]:28s} T{T}: held {np.sqrt(np.mean((p-y)**2)):.4f} ({np.sqrt(np.mean((p[0::2]-y[0::2])**2)):.4f}/{np.sqrt(np.mean((p[1::2]-y[1::2])**2)):.4f}) dSSE14 {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f}) top1 {top.mean():.4f}'
            Ip, Lp = self.heldpost(c, T); Lp = lognorm(Lp); hh = Ip == d['tl'][:, None]; v = d['tc'] > 0.99
            nll = -np.where(hh.any(1), (hh * Lp).sum(1), -14.0)[v].mean(); r += f' nll {nll:.4f}'
            od = np.argsort((p - y) ** 2 - self.e14); r += f' x10 {((p - y) ** 2 - self.e14)[od[10:]].sum():+.1f}'
            if ref is not None:
                dr = (p - y) ** 2 - ref; r += f'  d15 {dr.sum():+.1f} ({dr[0::2].sum():+.1f}/{dr[1::2].sum():+.1f})'
            print(r, flush=True); out[T] = (p - y) ** 2
        return out


def screen(g):
    cx = Ctx(g.nseed); cfgs = json.load(open(g.cfgs))
    ref = cx.evalc(dict(name='tmpl15', set='base,pose,look', K=12, l2=0.003, conf=0.9, Ts=[1.1]))[1.1]
    for c in cfgs:
        try: cx.evalc(c, ref)
        except Exception as e: print('FAIL', c.get('name'), repr(e), flush=True)
    print('SCREEN_DONE', flush=True)


def test_scores(cx, c, quiet=False):
    """all-held model on test features (blend: weighted sum of parts)."""
    if 'blend' in c: return sum(wb * test_scores(cx, sc, quiet)[0] for sc, wb in c['blend']), *test_scores(cx, c['blend'][0][0], quiet)[1:]
    d = cx.d; K = c.get('K', 12)
    X, ii, cc, nm = cx.arrays(cx.dh, c['set'].split(','), K); tl, tc = d['tl'][ii], d['tc'][ii]; hit = cc == tl[:, None]
    wt = cx.weights(c, tc) * hit.any(1); ok = wt > 0; m = fitw(X[ok], hit.argmax(1)[ok], wt[ok], c['l2'])
    if not quiet: print('  w(all):', ' '.join(f'{a}={m.w[j]:+.2f}' for j, a in enumerate(nm)), flush=True)
    Xt, it, ct, _ = cx.arrays(cx.test_df(), c['set'].split(','), K); return m(Xt), it, ct


def build(g):
    c = json.loads(g.cfg); c.setdefault('name', g.tag); T = c['Ts'][0]; cx = Ctx(g.nseed); d = cx.d
    Ih, Lh = cx.heldpost(c, T); test_scores(cx, c); It_, Lt_ = cx.testpost(c, T)
    p = cx.run(dict(d, It=It_, Lt=Lt_), Ih, Lh); y = d['y']; de = (p - y) ** 2 - cx.e14
    print(f'{g.tag} T{T} held (own test side) {np.sqrt(np.mean((p-y)**2)):.4f} ({np.sqrt(np.mean((p[0::2]-y[0::2])**2)):.4f}/{np.sqrt(np.mean((p[1::2]-y[1::2])**2)):.4f}) dSSE14 {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f})', flush=True)
    for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
        np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
    from softmask import base_mask, unl_logw, predict_soft
    M = np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64); base = base_mask()
    lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
    sub = lambda I_, L_: predict_soft(M, lu, I_, L_, d['tp'], 1.0, alpha_s=1.0, ks=8, T_s=0.0)
    ss = pd.read_csv(P('data', 'sample_submission.csv')); ref = pd.read_csv(P('submissions', 'tgap_tmpl14.csv')).result.values
    q = sub(*cx.tie_eq(d['It'], d['Lt'], cx.TZ['test'], 0.5)[:2])
    print('check: tmpl14 replica vs submissions/tgap_tmpl14.csv max abs diff %.2e' % np.abs(q - ref).max())
    p = sub(It_, Lt_); ss['result'] = p; out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
    r15 = pd.read_csv(P('submissions', 'tgap_tmpl15.csv')).result.values
    print(out, 'mean %.4f std %.4f; rms diff vs tmpl14 %.4f vs tmpl15 %.4f' % (p.mean(), p.std(), np.sqrt(np.mean((p - ref) ** 2)), np.sqrt(np.mean((p - r15) ** 2))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['feats', 'screen', 'build'])
    ap.add_argument('--K', type=int, default=24); ap.add_argument('--cfgs'); ap.add_argument('--cfg'); ap.add_argument('--tag', default='tmpl16')
    ap.add_argument('--nseed', type=int, default=20)
    g = ap.parse_args(); print(vars(g), flush=True)
    if g.mode == 'feats': build_feats(g.K)
    elif g.mode == 'screen': screen(g)
    else: build(g)
