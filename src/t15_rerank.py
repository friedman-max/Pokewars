"""t15: learned candidate re-ranker on top of the tmpl14 2-source pool (committee + template source).
For every image with template fits (out/tmpl12/a2gxd; same deep merge as t14_score.fd: deep fit accepted beyond 10 nats) take
the pooled top-K candidates and build per-candidate features (pooled / committee / template-source log probs and ranks, raw
template score gap, best-fit pose parameters + search-limit flags, sprite-variant kind, deep flag, silhouette IoU with the
template-top / pooled-top class, optional truth-blind dense p2 refit gap).  A conditional-logit (softmax over the K candidates)
model with the pooled log prob as a free-coefficient offset is fit on held images with confident pseudo truth (v3_top conf >
0.99), cross-fitted over 5 folds of held battle-graph components (no image is scored by a model that saw it or any image it
battled).  Re-ranked top-K mass replaces the pooled mass; tie split (tmpl14) applied after.
  python -I t15_rerank.py feats                       -> out/t15/feat_{held,test}.npz
  python -I t15_rerank.py eval [--set base,pose,...] [--l2 ..] [--hid 0]   (held OOF; test from the all-held model)
  python -I t15_rerank.py build --tag tmpl15 ...      -> probs/<tag>_{unl,test}_top32.npz (pooled posterior; use with tgap2 --tags <tag> --params none)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, glob, json, pickle, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipeline import P, held
from tgap_lib import lognorm

torch.set_num_threads(2)
OUT = P('out', 't15'); os.makedirs(OUT, exist_ok=True)
PRM = ['ang', 'blur', 'scale', 'sig', 'shear', 'eps', 'aniso', 'erase', 'll']
KG = ['oa', 'home', 'fd', 'bd', 'oafam', 'sg', 'v1', 'v2', 'vnew']


def kgroup(k):
    if k in ('oa', 'home', 'fd', 'bd'): return KG.index(k)
    if k in ('homef', 'homecf', 'oacf'): return 4
    if k.startswith('sg_'): return 5
    if k.startswith('v1'): return 6
    if k.startswith('v2'): return 7
    return 8


def fits(split, margin=10.0):
    """per (image ix, class): final score, chosen row params, deep flag, deep gain (t14_score.fd recipe, vp old)."""
    import t14_score as ts, tmpl7_eval as t7
    vpv = ts.vpen('old'); o = t7.parse_pen('as_=200'); kg = np.array([kgroup(m['kind']) for m in ts.META])
    R = {k: [] for k in ['ix', 'cls', 'fin', 'deep', 'gain', 'kg', 'flip'] + PRM}
    for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o)
        deep = z['src'] >= 3; key = z['img'].astype(np.int64) * 2000 + z['cls']; uk, inv = np.unique(key, return_inverse=True)
        best = {}
        for msk, nm in ((~deep, 'b'), (deep, 'd')):
            sv = np.where(msk, s, -np.inf); od = np.lexsort((-sv, inv)); first = od[np.r_[True, inv[od][1:] != inv[od][:-1]]]
            best[nm] = (first, sv[first])   # first[j] = row of best fit for key j (sorted by inv = j order)
        b1, b2 = best['b'][1], best['d'][1]; g = b2 - b1; use_d = g > margin
        row = np.where(use_d, best['d'][0], best['b'][0]); fin = b1 + np.maximum(g - margin, 0)
        R['ix'].append(z['ix'][uk // 2000]); R['cls'].append(uk % 2000); R['fin'].append(fin); R['deep'].append(use_d)
        R['gain'].append(np.clip(np.nan_to_num(g, neginf=-50), -50, 200))
        R['kg'].append(kg[z['S'][row, 0].astype(np.int64)]); R['flip'].append(z['S'][row, 1] < 0)
        for k in PRM: R[k].append(z[k][row])
    return {k: np.concatenate(v) for k, v in R.items()}


def dense(split):
    import t14_score as ts
    if not glob.glob(P('out', 'tgpu', 't14_dense', f'{split}_[0-9][0-9][0-9].npz')): return None
    return ts.prec_fd(split, ts.vpen('old'), name='t14_dense')


def pooled(tags=('tmpl14',)):
    from pool2 import load_sources, combine
    from tgap2 import load_params, mapped_test
    tags = list(tags); hs, hn = load_sources(tags, 'held'); ts_, tn = load_sources(tags, 'test')
    prm = load_params(tags); tsm, _ = mapped_test(tags, hs, ts_, 'auto', 0.03)
    return dict(held=(hs, combine(hs, 'loglin', prm)), test=(tsm, combine(tsm, 'loglin', prm)), hn=hn, tn=tn)


def build_feats(K):
    import tmpl12_cal as tc
    pp = pooled()
    for split in ('held', 'test'):
        srcs, (I, L) = pp[split]; L = lognorm(L); F = fits(split); D = dense(split)
        Ic, Lc = srcs[0]; Lc = lognorm(Lc); It, Lt = srcs[1]; Lt = lognorm(Lt)
        order = np.lexsort((F['cls'], F['ix'])); F = {k: v[order] for k, v in F.items()}
        st = np.r_[0, np.where(np.diff(F['ix']))[0] + 1, len(F['ix'])]; imgs = F['ix'][st[:-1]]
        rows = []
        for a, b, i in zip(st[:-1], st[1:], imgs):
            fc = F['cls'][a:b]; fin = F['fin'][a:b]; top_t = int(fc[fin.argmax()]); fmax = fin.max()
            rk = np.empty(b - a, int); rk[np.argsort(-fin)] = np.arange(b - a)
            pos = {int(c): j for j, c in enumerate(fc)}; bblur = F['blur'][a + fin.argmax()]
            cpos = {int(c): j for j, c in enumerate(Ic[i])}; tpos = {int(c): j for j, c in enumerate(It[i])}
            for r in range(K):
                c = int(I[i, r]); j = pos.get(c); x = {'img': i, 'cls': c, 'r': r, 'lp': L[i, r]}
                jc = cpos.get(c); x['lpc'] = Lc[i, jc] if jc is not None else Lc[i, -1] - 1; x['rkc'] = jc if jc is not None else 40
                jt = tpos.get(c); x['lpt'] = Lt[i, jt] if jt is not None else Lt[i, -1] - 1
                x['has'] = j is not None; x['bblur'] = bblur; x['iou_t'] = tc.iou(c, top_t) if c != top_t else 1.0
                x['iou_p'] = tc.iou(c, int(I[i, 0])) if c != int(I[i, 0]) else 1.0
                if j is not None:
                    x['tg'] = fin[j] - fmax; x['rkt'] = rk[j]
                    for k in PRM + ['deep', 'gain', 'kg', 'flip']: x[k] = F[k][a + j]
                if D is not None: x['dn'] = D.get((int(i), c), np.nan)
                rows.append(x)
        df = pd.DataFrame(rows)
        if D is not None:   # dense gap: within image, relative to the best dense score among candidates with dense fits
            df['dgap'] = df['dn'] - df.groupby('img')['dn'].transform('max')
        df.to_parquet(os.path.join(OUT, f'feat_{split}.parquet')) if False else df.to_pickle(os.path.join(OUT, f'feat_{split}.pkl'))
        print(split, 'images', len(imgs), 'rows', len(df), 'with fits', df['has'].mean().round(3), flush=True)


def design(df, sets):
    """feature matrix (n, f) and names; column 0 = pooled logp (offset)."""
    h = df['has'].values.astype(np.float32); tg = np.clip(df['tg'].fillna(-60).values, -60, 0) / 10
    cols = {'lp': df['lp'].values}
    if 'base' in sets:
        cols.update(lpc=df['lpc'].values, rkc=np.log1p(df['rkc'].values), lpt=df['lpt'].values, tg=tg * h, nofit=1 - h,
                    rkt=np.log1p(df['rkt'].fillna(40).values) * h, tg2=np.minimum(tg, -0.5) * h)
    if 'pose' in sets:
        f = lambda k, d=0.0: np.nan_to_num(df[k].values.astype(np.float64), nan=d)
        ang = np.abs(f('ang')); bl = f('blur', 1.0); sc = f('scale', 1.0)
        cols.update(angf=np.maximum(ang - 75, 0) / 15 * h, ang=ang / 90 * h, blur=(bl - 1) * h, blurf=np.maximum(bl - 1.5, 0) * 5 * h,
                    sclo=np.maximum(0.7 - sc, 0) * 10 * h, schi=np.maximum(sc - 1.35, 0) * 10 * h, lsc=np.log(sc) * h,
                    shear=np.abs(f('shear')) * h, aniso=np.abs(np.log(f('aniso', 1.0))) * h, eps=f('eps') * 10 * h,
                    sig=(f('sig', 30) - 30) / 10 * h, erase=f('erase') / 100 * h)
        bb = df['bblur'].values
        cols.update(tg_bb=tg * h * np.maximum(bb - 0.9, 0), tg_ang=tg * cols['angf'], tg_blf=tg * cols['blurf'],
                    tg_sc=tg * (cols['sclo'] + cols['schi']))
    if 'kind' in sets:
        kg = df['kg'].fillna(-1).values.astype(int)
        for j, nm in enumerate(KG[1:], 1): cols['k_' + nm] = (kg == j) * h
        cols['flip'] = df['flip'].fillna(False).values.astype(float) * h
    if 'deep' in sets:
        dp = df['deep'].fillna(False).values.astype(float) * h
        cols.update(deep=dp, dgain=np.maximum(df['gain'].fillna(0).values - 10, 0) / 10 * dp, tg_deep=tg * dp)
    if 'look' in sets:
        cols.update(iou_t=df['iou_t'].values, iou_p=df['iou_p'].values, look=(df['iou_t'].values > 0.75) * tg)
    if 'dense' in sets:
        dg = df['dgap'].values if 'dgap' in df else np.full(len(df), np.nan); hv = ~np.isnan(dg); dg = np.clip(np.nan_to_num(dg, nan=0), -60, 0) / 10
        cols.update(dgap=dg, dhas=hv.astype(float), dmt=(dg - tg) * hv)
    X = np.stack([np.asarray(v, np.float64) for v in cols.values()], 1).astype(np.float32)
    return X, list(cols)


def fitm(X, y, w0, l2, hid=0, steps=300):
    """conditional logit over K candidates: X (n, K, f), y (n,) truth slot. returns predict fn."""
    n, K, f = X.shape; Xt = torch.tensor(X); yt = torch.tensor(y)
    mu = Xt.reshape(-1, f).mean(0); sd = Xt.reshape(-1, f).std(0) + 1e-3; mu[0] = 0; sd[0] = 1
    Z = (Xt - mu) / sd
    w = torch.zeros(f); w[0] = 1.0; w.requires_grad_(True); ps = [w]
    if hid:
        torch.manual_seed(0); W1 = (torch.randn(f - 1, hid) * 0.1).requires_grad_(True); W2 = torch.zeros(hid, requires_grad=True); ps += [W1, W2]
    def sc(Z):
        s = Z @ w
        if hid: s = s + torch.tanh(Z[..., 1:] @ W1) @ W2
        return s
    opt = torch.optim.LBFGS(ps, max_iter=steps, line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(); L = -torch.log_softmax(sc(Z), 1).gather(1, yt[:, None]).mean()
        R = l2 * ((w[1:] ** 2).sum() + (w[0] - 1) ** 2) + (l2 * ((W1 ** 2).sum() + (W2 ** 2).sum()) if hid else 0)
        (L + R).backward(); return L + R
    opt.step(loss)
    def pred(Xn):
        with torch.no_grad(): return sc((torch.tensor(Xn) - mu) / sd).numpy()
    pred.w = dict(zip(range(f), w.detach().numpy().round(3)))
    return pred


def load_df(split):
    return pd.read_pickle(os.path.join(OUT, f'feat_{split}.pkl'))


def to3(df, X, K):
    n = len(df) // K; assert (df['r'].values.reshape(n, K) == np.arange(K)).all()
    return X.reshape(n, K, -1), df['img'].values.reshape(n, K)[:, 0], df['cls'].values.reshape(n, K)


def apply(I, L, imgs, cls, S, T=1.0):
    """replace the top-K mass of pooled (I, L) on images imgs by softmax(S / T) (keep the total top-K mass)."""
    I = I.copy(); L = lognorm(L).astype(np.float64); K = cls.shape[1]
    assert (I[imgs, :K] == cls).all()
    mk = np.logaddexp.reduce(L[imgs, :K], 1); s = S / T; s = s - np.logaddexp.reduce(s, 1)[:, None]
    L[imgs, :K] = mk[:, None] + s
    o = np.argsort(-L, 1); return np.take_along_axis(I, o, 1), np.take_along_axis(L, o, 1).astype(np.float32)


def components(pl, n):
    par = np.arange(n)
    def f(a):
        while par[a] != a: par[a] = par[par[a]]; a = par[a]
        return a
    for a, b in pl: par[f(a)] = f(b)
    return np.array([f(i) for i in range(n)])


def run_eval(g, final=False):
    from t13_erran import load, run, hs as fmt
    from t14_score import tie_eq
    sets = g.set.split(','); d = load(['tmpl14']); y = d['y']
    TZ = np.load(P('out', 't14', 'tie_tmpl14.npz'))
    dh, dt = load_df('held'), load_df('test'); K = int(dh['r'].max()) + 1
    Xh, nm = design(dh, sets); Xt, _ = design(dt, sets)
    Xh, ih, ch = to3(dh, Xh, K); Xt, it, ct = to3(dt, Xt, K)
    tl, tc = d['tl'][ih], d['tc'][ih]; hit = ch == tl[:, None]; ok = (tc > g.conf) & hit.any(1); yy = hit.argmax(1)
    comp = components(d['pl'], len(d['hn'])); cu = np.unique(comp); S = np.zeros(Xh.shape[:2])
    for sd in range(g.seed, g.seed + g.nseed):   # OOF scores averaged over several fold assignments (each still out-of-fold)
        rng = np.random.RandomState(sd); fm = dict(zip(cu, rng.randint(0, g.folds, len(cu)))); fold = np.array([fm[comp[i]] for i in ih])
        for k in range(g.folds):
            tr = ok & (fold != k); m = fitm(Xh[tr], yy[tr], None, g.l2, g.hid); S[fold == k] += m(Xh[fold == k]) / g.nseed
    mall = fitm(Xh[ok], yy[ok], None, g.l2, g.hid); St = mall(Xt)
    if g.tset:   # test side from a model on a different feature set (e.g. without held-only dense features)
        Xh2, _ = design(dh, g.tset.split(',')); Xt2, _ = design(dt, g.tset.split(','))
        St = fitm(to3(dh, Xh2, K)[0][ok], yy[ok], None, g.l2, g.hid)(to3(dt, Xt2, K)[0])
    print('features', len(nm), 'train imgs', ok.sum(), '/', len(ih), 'truth in top-K', hit.any(1).mean().round(4), flush=True)
    print('  w(all):', ' '.join(f'{a}={mall.w[j]:+.2f}' for j, a in enumerate(nm)), flush=True)
    base_top = ch[:, 0] == tl; new_top = ch[np.arange(len(ch)), S.argmax(1)] == tl
    print(f'  top1 acc in scope (all imgs): base {base_top.mean():.4f} rerank {new_top.mean():.4f}  fixed {(new_top & ~base_top).sum()} broken {(~new_top & base_top).sum()}', flush=True)
    p0 = run(dict(d, It=tie_eq(d['It'], d['Lt'], TZ['test'], 0.5)[0], Lt=tie_eq(d['It'], d['Lt'], TZ['test'], 0.5)[1]), *tie_eq(d['Ih'], d['Lh'], TZ['held'], 0.5)[:2])
    e0 = (p0 - y) ** 2; print('  base tmpl14 held', fmt(p0, y), flush=True)
    res = {}
    for T in [float(t) for t in g.Ts.split(',')]:
        Ih, Lh = apply(d['Ih'], d['Lh'], ih, ch, S, T); It_, Lt_ = apply(d['It'], d['Lt'], it, ct, St, T)
        if not g.notie: Ih, Lh, _ = tie_eq(Ih, Lh, TZ['held'], 0.5); It_, Lt_, _ = tie_eq(It_, Lt_, TZ['test'], 0.5)
        p = run(dict(d, It=It_, Lt=Lt_), Ih, Lh); de = (p - y) ** 2 - e0
        def nll(I_, L_):
            L_ = lognorm(L_); h = I_[ih] == tl[:, None]; return np.where(h.any(1), (h * L_[ih]).sum(1), -14.0)
        a0, a1 = nll(d['Ih'], d['Lh']), nll(Ih, Lh); v = tc > 0.99
        print(f'  T{T}: truth NLL on conf imgs base {-a0[v].mean():.4f} new {-a1[v].mean():.4f}; sum over wrong-base {-(a1-a0)[v & ~base_top].sum():+.1f} right-base {-(a1-a0)[v & base_top].sum():+.1f}', flush=True)
        print(f'  T{T}: held {fmt(p, y)}  dSSE {de.sum():+.1f} ({de[0::2].sum():+.1f} / {de[1::2].sum():+.1f})', flush=True)
        res[T] = (Ih, Lh, It_, Lt_)
        if os.environ.get('T15DBG'):
            pl = d['pl']; o = np.argsort(-np.abs(de))[:14]; P0 = np.exp(lognorm(d['Lh'])); P1 = np.exp(lognorm(Lh))
            for r in o:
                print(f'   row {r} h{r%2} dSSE {de[r]:+.2f} y {y[r]:.2f} p {p0[r]:.2f}->{p[r]:.2f} | ' + ' | '.join(
                    f'img {i} tl {d["tl"][i]} tc {d["tc"][i]:.2f} top {d["Ih"][i,0]}:{P0[i,0]:.2f} -> {Ih[i,0]}:{P1[i,0]:.2f}' for i in pl[r]))
    return res, d


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['feats', 'eval', 'build'])
    ap.add_argument('--K', type=int, default=12); ap.add_argument('--set', default='base,pose,kind,deep,look')
    ap.add_argument('--l2', type=float, default=1e-3); ap.add_argument('--hid', type=int, default=0)
    ap.add_argument('--conf', type=float, default=0.99); ap.add_argument('--folds', type=int, default=5); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--nseed', type=int, default=1)
    ap.add_argument('--Ts', default='1.0'); ap.add_argument('--notie', action='store_true'); ap.add_argument('--tag', default='tmpl15'); ap.add_argument('--tset', default='')
    g = ap.parse_args(); print(vars(g), flush=True)
    if g.mode == 'feats': build_feats(g.K)
    else:
        res, d = run_eval(g)
        if g.mode == 'build':
            Ih, Lh, It_, Lt_ = res[float(g.Ts.split(',')[0])]
            for nm_, I_, L_, names in (('unl', Ih, Lh, d['hn']), ('test', It_, Lt_, pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values)):
                np.savez_compressed(P('probs', f'{g.tag}_{nm_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
                pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{nm_}_names.csv'), index=False)
            print('written probs/' + g.tag + '_{unl,test}_top32.npz (FINAL pooled posterior incl. tie split; NOT a tgap2 source)')
            from softmask import base_mask, unl_logw, predict_soft
            from t14_score import tie_eq
            M = np.load(P('models', 'matrix_ens_ps3.npy')).astype(np.float64); base = base_mask()
            lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=8)
            sub = lambda I_, L_: predict_soft(M, lu, I_, L_, d['tp'], 1.0, alpha_s=1.0, ks=8, T_s=0.0)
            ss = pd.read_csv(P('data', 'sample_submission.csv')); ref = pd.read_csv(P('submissions', 'tgap_tmpl14.csv')).result.values
            TZ = np.load(P('out', 't14', 'tie_tmpl14.npz')); q = sub(*tie_eq(d['It'], d['Lt'], TZ['test'], 0.5)[:2])
            print('check: tmpl14 replica vs submissions/tgap_tmpl14.csv max abs diff %.2e' % np.abs(q - ref).max())
            p = sub(It_, Lt_); ss['result'] = p; out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
            print(out, 'mean %.4f std %.4f; rms diff vs tmpl14 %.4f' % (p.mean(), p.std(), np.sqrt(np.mean((p - ref) ** 2))))
