"""t27: template-side candidate scorer trained on the t24 labeled template fits (20500 non-held labeled images x 12 candidates =
truth + 11 hard negatives; Kaggle job vlab:lab:a2:R16:N6:P4 -> out/t24/k/vlab_lab_a2_R16_N6_P4.npz), applied to every held / test
a2gxd candidate fit.  NO committee / CNN inputs (they were trained on labeled images).
Per-candidate inputs (same definition on both sides; row = best fit per (image, class) under the t15 template score):
  template score s (ll + 1.2 erase - vpen - shear pen), gap to the image's best fitted class, rank by s, pose + limit hinges,
  noise params (eps, sig, erase) and their difference to the image's best fit, t18 pose log prior (w0 row) and its difference
  to the best fit, t17 residual features (extra, miss, missb, bnd) rendered at the fit, variant kind group, flip.
Search mismatch: lab rows come from one deep() search (coarse R16 over all variants, best 6 refined with a2, src 3); held / test
scores are a2gx (+ tmpl12 deep fits accepted only beyond a 10-nat margin).  Held measurement (pairs with both): deep - basic for
pseudo-truth pairs median -0.1, 95% 3.0; for other pairs median +0.2, 95% 7.0 -> lab negatives are scored by a slightly
stronger search than held negatives.  Held features can use either the production margin rule ('m10') or the raw union max
('raw', closer to a single strong search); `held` mode reports transfer for both.
  python -I t27_lab.py lab        -> out/t27/lab_rows.pkl     (best row per lab pair + lpp + residual features)
  python -I t27_lab.py split      -> out/t27/rows_{held,test}.pkl (every a2gxd (img, cls): s_m10, s_raw, pose, lpp, resid)
  python -I t27_lab.py val        (lab split: raw template vs linear / MLP / HGB scorers; top-1, NLL)
  python -I t27_lab.py held       (held pseudo-truth transfer check)
  python -I t27_lab.py score --model mlp --hs m10  -> out/t27/tsc_<model>_<hs>_{held,test}.pkl (img, cls, tl = scorer logit)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '3')
import sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
from pipeline import P

torch.set_num_threads(3)
OUT = P('out', 't27'); os.makedirs(OUT, exist_ok=True)
POSE = ['ang', 'scale', 'tx', 'ty', 'shear', 'aniso', 'blur', 'sig', 'eps', 'erase', 'll']


def kg_of(v):
    import t14_score as ts, t15_rerank as t15
    kg = np.array([t15.kgroup(m['kind']) for m in ts.META]); return kg[np.asarray(v, np.int64)]


def resid(X, df, chunk=4096):
    """t17_resid features for rows df (column 'li' indexes X)."""
    import t17_resid as tr, torch.nn.functional as F
    M = torch.tensor(np.load(P('out', 'tmpl9', 'assets', 'masks.npz'))['masks'], dtype=torch.uint8); xs = torch.tensor(X.astype(np.float32)); out = []
    for a in range(0, len(df), chunk):
        d = df.iloc[a:a + chunk]; m = tr.render(M, d); x = xs[torch.tensor(d['li'].values)]
        valid = ~((x == 25) | (x == 245)); vf = valid.float()
        n = vf.sum((1, 2)); sm = (m * vf).sum((1, 2)); smm = (m * m * vf).sum((1, 2)); sx = (x * vf).sum((1, 2)); smx = (m * x * vf).sum((1, 2))
        det = n * smm - sm * sm; dlt = (n * smx - sm * sx) / det.clamp(min=1e-6); bg = (sx - dlt * sm) / n
        dlt = torch.where(dlt > -20, torch.full_like(dlt, -20.0), dlt)
        z = (x - bg[:, None, None]) / dlt[:, None, None]; zs = tr.med3(z, valid)
        sig = torch.tensor(d['sig'].values, dtype=torch.float32).clamp(min=5)
        r = (x - bg[:, None, None] - dlt[:, None, None] * m) / sig[:, None, None]
        ob = (m < 0.2).float(); ib = (m > 0.8).float(); bd = ((m >= 0.2) & (m <= 0.8)).float() * vf
        mi = (0.5 - zs).clamp(0, 1) * ib
        f = dict(extra=((zs - 0.5).clamp(0, 1) * ob).sum((1, 2)).numpy(), miss=mi.sum((1, 2)).numpy(),
                 bnd=((r * r * bd).sum((1, 2)) / bd.sum((1, 2)).clamp(min=1)).numpy())
        f['missb'] = f['miss'] - tr.box_max(mi).numpy(); out.append(pd.DataFrame(f))
        if a % (chunk * 10) == 0: print('resid', a, len(df), flush=True)
    return pd.concat(out, ignore_index=True)


def lab_overlap():
    """lab images that were also used to fit the t18 pose prior (t18_labfit selection, 4 per class)."""
    from t18_labfit import lab_table
    L = lab_table(); sel = L.sample(frac=1, random_state=18).groupby('c').head(4); return set(sel.i.tolist())


def lab(g):
    from t24_vnet import tscore
    import t18_prior as tp
    z = np.load(P('out', 't24', 'k', 'vlab_lab_a2_R16_N6_P4.npz')); z = {k: z[k] for k in z.files if k not in ('sec', 'coarse_sec')}
    s = tscore(z); lp = tp.Prior()(z); sel = np.load(P('out', 't24', 'lab_sel.npz'))
    key = z['img'].astype(np.int64) * 2000 + z['cls']; od = np.lexsort((-s, key)); f = od[np.r_[True, key[od][1:] != key[od][:-1]]]
    R = pd.DataFrame(dict(li=z['img'][f].astype(np.int64), cls=z['cls'][f].astype(np.int64), v=z['S'][f, 0].astype(np.int64), flip=z['S'][f, 1],
                          s=s[f], lpp=lp[f], **{k: z[k][f] for k in POSE}))
    R['y'] = (R.cls.values == sel['c'][R.li.values]).astype(np.int8); R['low'] = sel['low'][R.li.values]; R['kg'] = kg_of(R.v.values)
    ov = lab_overlap(); R['ov18'] = np.isin(sel['i'][R.li.values], list(ov)).astype(np.int8)
    X = np.load(P('kaggle', 'tgpu', 'ds', 'lab.npz'))['X']
    Q = resid(X, R); R = pd.concat([R.reset_index(drop=True), Q], axis=1)
    R.to_pickle(os.path.join(OUT, 'lab_rows.pkl')); print('lab rows', len(R), 'images', R.li.nunique(), 'prior-overlap images', R[R.ov18 == 1].li.nunique(), flush=True)


def split_rows(g):
    """every a2gxd (img, cls) of held / test: margin-rule score + raw union max + row params (margin-rule row), lpp_w0, resid."""
    import t14_score as ts, tmpl7_eval as t7
    vpv = ts.vpen('old'); o = t7.parse_pen('as_=200')
    for split in ('held', 'test'):
        R = []
        for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
            z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o)
            deep = z['src'] >= 3; key = z['img'].astype(np.int64) * 2000 + z['cls']; uk, inv = np.unique(key, return_inverse=True); best = {}
            for msk, nm in ((~deep, 'b'), (deep, 'd')):
                sv = np.where(msk, s, -np.inf); od = np.lexsort((-sv, inv)); first = od[np.r_[True, inv[od][1:] != inv[od][:-1]]]
                best[nm] = (first, sv[first])
            gd = best['d'][1] - best['b'][1]; row = np.where(gd > 10, best['d'][0], best['b'][0])
            fin = best['b'][1] + np.maximum(np.nan_to_num(gd, neginf=-1e9) - 10, 0); raw = np.maximum(best['b'][1], best['d'][1])
            R.append(pd.DataFrame(dict(img=z['ix'][uk // 2000], cls=uk % 2000, v=z['S'][row, 0].astype(np.int64), flip=z['S'][row, 1],
                                       s_m10=fin, s_raw=raw, **{k: z[k][row] for k in POSE})))
        R = pd.concat(R, ignore_index=True); R['kg'] = kg_of(R.v.values)
        pr = pd.read_pickle(P('out', 't18', f'prior_{split}.pkl')).set_index(['img', 'cls'])['lpp_w0']
        rs = pd.read_pickle(P('out', 't17', f'resid_{split}.pkl')).set_index(['img', 'cls'])[['extra', 'miss', 'missb', 'bnd']]
        mi = pd.MultiIndex.from_arrays([R.img.values, R.cls.values]); R['lpp'] = pr.reindex(mi).values
        for k in rs.columns: R[k] = rs[k].reindex(mi).values
        R.to_pickle(os.path.join(OUT, f'rows_{split}.pkl'))
        print(split, 'pairs', len(R), 'images', R.img.nunique(), 'lpp nan', R.lpp.isna().mean().round(4), 'resid nan', R.extra.isna().mean().round(4), flush=True)


def design(R, gcol, scol):
    """per-row feature matrix; R sorted by group. Within-group relative features use the group's best-score row."""
    s = R[scol].values.astype(np.float64); gi = R[gcol].values
    mx = pd.Series(s).groupby(gi).transform('max').values; top = s >= mx
    rk = pd.Series(-s).groupby(gi).rank(method='first').values - 1
    def at_top(v):
        t = pd.Series(np.where(top, v, np.nan)).groupby(gi).transform('max').values; return v - t
    f = lambda k: R[k].values.astype(np.float64)
    gap = np.clip(s - mx, -60, 0) / 10; ang = np.abs(f('ang')); bl = f('blur'); sc = f('scale'); lpp = np.clip(f('lpp'), -30, 0) / 5
    bb = pd.Series(np.where(top, bl, np.nan)).groupby(gi).transform('max').values
    C = dict(gap=gap, gap2=np.minimum(gap, -0.5), gap3=np.maximum(gap, -1.0), rk=np.log1p(rk), top=top.astype(float),
             ang=ang / 90, angf=np.maximum(ang - 75, 0) / 15, blur=bl - 1, blurf=np.maximum(bl - 1.5, 0) * 5,
             sclo=np.maximum(0.7 - sc, 0) * 10, schi=np.maximum(sc - 1.35, 0) * 10, lsc=np.log(sc), shear=np.abs(f('shear')),
             aniso=np.abs(np.log(f('aniso'))), eps=f('eps') * 10, sig=(f('sig') - 30) / 10, erase=f('erase') / 100,
             tr=np.sqrt(f('tx') ** 2 + f('ty') ** 2) / 5, lpp=lpp, dlpp=at_top(lpp), dsig=at_top(f('sig')) / 5, deps=at_top(f('eps')) * 10,
             derase=at_top(f('erase')) / 100, dblur=at_top(bl), bb=bb - 1, gap_bb=gap * np.maximum(bb - 0.9, 0),
             r_ex=np.log1p(np.nan_to_num(f('extra'))), r_mi=np.log1p(np.nan_to_num(f('miss'))), r_mb=np.log1p(np.maximum(np.nan_to_num(f('missb')), 0)),
             r_bd=np.log(np.maximum(np.nan_to_num(f('bnd'), nan=1.0), 0.1)), flip=(f('flip') < 0).astype(float))
    for k in ('r_ex', 'r_mi', 'r_mb'): C['d' + k] = at_top(C[k])
    kg = R['kg'].values
    for j in range(1, 9): C[f'k{j}'] = (kg == j).astype(float)
    return np.stack(list(C.values()), 1).astype(np.float32), list(C)


def groups(gi):
    st = np.r_[0, np.where(np.diff(gi) != 0)[0] + 1]; return st, np.r_[st[1:], len(gi)]


class Scorer:
    """listwise (softmax over each group's rows) scorer: linear or 1-hidden-layer MLP, L2 / weight decay. Ragged groups via segment ops."""
    def __init__(self, kind='lin', hid=32, l2=1e-3, epochs=60, seed=0, lr=3e-3):
        self.kind, self.hid, self.l2, self.epochs, self.seed, self.lr = kind, hid, l2, epochs, seed, lr

    def _f(self, Z):
        s = Z @ self.w
        if self.kind == 'mlp': s = s + torch.relu(Z @ self.W1 + self.b1) @ self.W2
        return s

    def fit(self, X, gi, y):
        torch.manual_seed(self.seed); X = torch.tensor(X); self.mu = X.mean(0); self.sd = X.std(0) + 1e-3; Z = (X - self.mu) / self.sd
        f = Z.shape[1]; self.w = torch.zeros(f, requires_grad=True); ps = [self.w]
        if self.kind == 'mlp':
            self.W1 = (torch.randn(f, self.hid) / np.sqrt(f)).requires_grad_(True); self.b1 = torch.zeros(self.hid, requires_grad=True)
            self.W2 = torch.zeros(self.hid, requires_grad=True); ps += [self.W1, self.b1, self.W2]
        _, inv = np.unique(gi, return_inverse=True); G = int(inv.max()) + 1; seg = torch.tensor(inv); yt = torch.tensor(y == 1)
        def nll(Zb, segb, ytb, Gb):
            s = self._f(Zb); mx = torch.full((Gb,), -1e9).scatter_reduce(0, segb, s.detach(), 'amax')
            lse = torch.zeros(Gb).index_add(0, segb, torch.exp(s - mx[segb])).log() + mx
            return (lse.sum() - s[ytb].sum()) / Gb
        if self.kind == 'lin':
            opt = torch.optim.LBFGS(ps, max_iter=500, line_search_fn='strong_wolfe')
            def cl():
                opt.zero_grad(); L = nll(Z, seg, yt, G) + self.l2 * (self.w ** 2).sum(); L.backward(); return L
            opt.step(cl)
        else:
            opt = torch.optim.AdamW(ps, lr=self.lr, weight_decay=0); rng = np.random.default_rng(self.seed)
            st, en = groups(inv); nb = max(1, G // 256)
            for ep in range(self.epochs):
                perm = rng.permutation(G)
                for b in np.array_split(perm, nb):
                    idx = np.concatenate([np.arange(st[q], en[q]) for q in b]); sb = np.repeat(np.arange(len(b)), en[b] - st[b])
                    L = nll(Z[idx], torch.tensor(sb), yt[idx], len(b)) + self.l2 * sum((p ** 2).sum() for p in (self.w, self.W1, self.W2))
                    opt.zero_grad(); L.backward(); opt.step()
                for gp in opt.param_groups: gp['lr'] = self.lr * 0.5 * (1 + np.cos(np.pi * (ep + 1) / self.epochs))
        return self

    def __call__(self, X):
        with torch.no_grad(): return self._f((torch.tensor(X) - self.mu) / self.sd).numpy().astype(np.float64)


def grp_metrics(sc, gi, y):
    """top-1 accuracy and mean truth NLL over groups with exactly one truth row (sc already on the logit scale)."""
    df = pd.DataFrame(dict(g=gi, s=sc, y=y)); df = df[df.groupby('g').y.transform('sum') == 1]
    mx = df.groupby('g').s.transform('max'); lse = np.log(np.exp(df.s - mx).groupby(df.g).sum()) + df.groupby('g').s.max()
    tru = df[df.y == 1].set_index('g').s; top = df.loc[df.groupby('g').s.idxmax()].set_index('g').y
    return top.mean(), (lse - tru).mean(), len(tru)


def fit_scale(sc, gi, y):
    """best a for softmax(a * sc) (raw template baseline)."""
    from scipy.optimize import minimize_scalar
    r = minimize_scalar(lambda a: grp_metrics(a * sc, gi, y)[1], bounds=(0.01, 3), method='bounded'); return r.x


MODELS = dict(lin=dict(kind='lin', l2=1e-4), mlp=dict(kind='mlp', hid=32, l2=1e-4, epochs=40), mlp64=dict(kind='mlp', hid=64, l2=3e-4, epochs=40))


def lab_xy():
    R = pd.read_pickle(os.path.join(OUT, 'lab_rows.pkl')).sort_values(['li', 'cls']).reset_index(drop=True)
    X, nm = design(R, 'li', 's'); return R, X, nm


def val(g):
    R, X, nm = lab_xy(); gi = R.li.values; y = R.y.values
    rng = np.random.default_rng(0); imgs = np.unique(gi); va_i = rng.choice(imgs, len(imgs) // 5, replace=False); va = np.isin(gi, va_i); tr = ~va
    hard = None
    a = fit_scale(R.s.values[tr], gi[tr], y[tr]); acc, nll, n = grp_metrics(a * R.s.values[va], gi[va], y[va])
    # hard subset of val: template margin < 5 nats or template wrong
    Dv = pd.DataFrame(dict(g=gi[va], s=R.s.values[va], y=y[va])); srt = Dv.sort_values(['g', 's'], ascending=[True, False])
    m2 = srt.groupby('g').s.apply(lambda q: q.iloc[0] - q.iloc[1]); tw = srt.groupby('g').y.first() == 0; hard = m2.index[(m2 < 5) | tw]
    hv = va & np.isin(gi, hard); lo = va & (R.low.values == 1); nov = va & (R.ov18.values == 0)
    def rep(nm_, sc):
        r = [f'{nm_:10s}']
        for lab_, m in (('all', va), ('hard', hv), ('lowsnr', lo), ('no-prior-overlap', nov)):
            acc, nll, n = grp_metrics(sc[m], gi[m], y[m]); r.append(f'{lab_} top1 {acc:.4f} nll {nll:.4f} (n {n})')
        print(' | '.join(r), flush=True)
    print(f'raw template scale a = {a:.3f}; val images {len(va_i)}, hard {len(hard)}', flush=True); rep('raw', a * R.s.values)
    for mn in g.models.split(','):
        m = Scorer(**MODELS[mn]).fit(X[tr], gi[tr], y[tr]); rep(mn, m(X))
        if mn == 'lin': print('  w:', ' '.join(f'{k}={v:+.2f}' for k, v in zip(nm, m.w.detach().numpy())), flush=True)
    if 'hgb' in g.extra:
        from sklearn.ensemble import HistGradientBoostingClassifier
        h = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, l2_regularization=1.0, random_state=0).fit(X[tr], y[tr])
        p = np.clip(h.predict_proba(X)[:, 1], 1e-9, 1 - 1e-9); sc = np.log(p / (1 - p)); b = fit_scale(sc[tr], gi[tr], y[tr]); rep('hgb', b * sc)


def split_xy(split, hs):
    R = pd.read_pickle(os.path.join(OUT, f'rows_{split}.pkl')).sort_values(['img', 'cls']).reset_index(drop=True)
    R['s'] = R['s_' + hs]; X, nm = design(R, 'img', 's'); return R, X


def held(g):
    """transfer check on held images with pseudo conf > 0.99 whose truth has a fit: rank all fitted classes of the image."""
    from t13_erran import load
    d = load(['tmpl12']); tl, tc = d['tl'], d['tc']
    R, X, nm = lab_xy(); ms = {mn: Scorer(**MODELS[mn]).fit(X, R.li.values, R.y.values) for mn in g.models.split(',')}
    a = fit_scale(R.s.values, R.li.values, R.y.values)
    for hs in ('m10', 'raw'):
        H, Xh = split_xy('held', hs); y = (H.cls.values == tl[H.img.values]).astype(np.int8); ok = (tc[H.img.values] > 0.99)
        ok &= pd.Series(y).groupby(H.img.values).transform('sum').values == 1; gi = H.img.values
        acc, nll, n = grp_metrics(a * H.s.values[ok], gi[ok], y[ok]); b = fit_scale(H.s.values[ok], gi[ok], y[ok])
        acc2, nll2, _ = grp_metrics(b * H.s.values[ok], gi[ok], y[ok])
        print(f'held [{hs}] images {n}: raw template (lab scale {a:.3f}) top1 {acc:.4f} nll {nll:.4f}; (held-fitted scale {b:.3f}) nll {nll2:.4f}', flush=True)
        for mn, m in ms.items():
            sc = m(Xh); acc, nll, _ = grp_metrics(sc[ok], gi[ok], y[ok]); c = fit_scale(sc[ok], gi[ok], y[ok]); _, nll3, _ = grp_metrics(c * sc[ok], gi[ok], y[ok])
            base_top = pd.DataFrame(dict(g=gi[ok], s=H.s.values[ok], y=y[ok])); bt = base_top.loc[base_top.groupby('g').s.idxmax()].set_index('g').y
            nt = pd.DataFrame(dict(g=gi[ok], s=sc[ok], y=y[ok])); nt = nt.loc[nt.groupby('g').s.idxmax()].set_index('g').y
            print(f'   {mn:6s} top1 {acc:.4f} nll {nll:.4f} (refit scale {c:.3f}: nll {nll3:.4f}); fixed {int((nt & ~bt).sum())} broken {int((~nt & bt).sum())}', flush=True)


def score(g):
    R, X, nm = lab_xy(); sc = []
    for sd in range(g.nseed):
        m = Scorer(**dict(MODELS[g.model], seed=sd)).fit(X, R.li.values, R.y.values); sc.append(m)
    for split in ('held', 'test'):
        H, Xh = split_xy(split, g.hs); v = np.mean([m(Xh) for m in sc], 0)
        pd.DataFrame(dict(img=H.img.values, cls=H.cls.values, tl=v)).to_pickle(os.path.join(OUT, f'tsc_{g.model}_{g.hs}_{split}.pkl'))
        print(split, 'scored', len(H), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['lab', 'split', 'val', 'held', 'score'])
    ap.add_argument('--models', default='lin,mlp'); ap.add_argument('--extra', default=''); ap.add_argument('--model', default='mlp')
    ap.add_argument('--hs', default='m10'); ap.add_argument('--nseed', type=int, default=3)
    g = ap.parse_args(); print(vars(g), flush=True)
    {'lab': lab, 'split': split_rows, 'val': val, 'held': held, 'score': score}[g.mode](g)
