"""t29: combiner study -- how identity uncertainty is combined with the matchup matrix (posteriors and matrix fixed).
Held environment = tgap_lib.predict_soft_x (held rows in-set + the 80k test rows as extra exclusion rows), split into
an exclusion stage (in-set pair posteriors -> dense log-weight) and a prediction stage (E[M] per row), so that
per-row predictive temperatures / shrinkage can be tuned without recomputing the exclusion.
Parameters (held env | test build counterpart):
  a_h  in-set weight of the held rows        | (no direct analog; tied to a_x for builds)
  a_x  weight of the test rows' exclusion    | alpha_s of the test build (in-set term)
  a_u  weight of the unlabeled-train term    | same (unl rows incl. held, pseudo v3_top)
  T_s  temperature of the in-set posteriors  | same;  ks: in-set top-k
  --ufloor c: unl log-weight floored at -c; --cap c: total exclusion log-weight (unl + in-set) floored at -c
  --ku / --Tu  top-k and temperature (beliefs^(1/Tu)) of the unlabeled-train pseudo beliefs (default 8 / 1)
  T    predictive temperature (global), trow: per-image predictive temperature by confidence bin
Usage (all from src/, OMP 4):
  python -I t29_comb.py grid   [--ptag tmpl20] [--Mh ../out/t25/nh_h10_M.npy] --grid "a_h:a_x:T_s:ks[:a_u[:T]],..."
  python -I t29_comb.py trow   [...] --base "a:T_s:ks[:a_u]"      (per-row temperature, 2-fold cross-fit on held halves)
  python -I t29_comb.py shrink [...] --base ...                    (entropy/variance-binned shrinkage, 2-fold cross-fit)
  python -I t29_comb.py order  [...]                               (id1<id2 / duplicate-exclusion audit)
  python -I t29_comb.py build  --ptag P --tag T --M ../out/t25/all_h10_M.npy --base ... [--trow FILE]
Baseline = tmpl26 = a_h a_x 0.8, T_s 1, ks 8, a_u 1, T 1 (reproduces held 0.4346)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '4')
import sys, argparse, time, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P, N
from softmask import softmax_T, accum_logw, base_mask, unl_logw

OUT = P('out', 't29'); os.makedirs(OUT, exist_ok=True)
BINS = np.array([0.5, 0.8, 0.95, 0.99, 0.999])          # top-1 prob bin edges (T=1 posteriors)


def lognorm(L):
    L = L.astype(np.float64); m = L.max(1, keepdims=True)
    return L - (m + np.log(np.exp(L - m).sum(1, keepdims=True)))


class Env:
    """One prediction environment: rows `pairs` over images (I, L), extra exclusion rows, fixed weights."""
    def __init__(self, M, base, unl, I, L, pairs, extra=None):
        self.M, self.base, self.unl, self.I, self.L, self.pairs, self.extra = M, base, unl, I, L, pairs, extra
        self.lbase = np.where(base, 0.0, -np.inf)

    ufloor = None; cap = None      # optional floor of the unl log-weight / of the total exclusion log-weight (pred only)

    def ulog(self, a_u):
        u = a_u * self.unl
        return u if self.ufloor is None else np.maximum(u, -self.ufloor)

    def Wf(self, a_u): return np.exp(self.lbase + self.ulog(a_u))

    def _set_post(self, I, L, pairs, Wf, Ts, ks):
        q = softmax_T(L.astype(np.float64), Ts); a, b = pairs[:, 0], pairs[:, 1]; ia, ib = I[a, :ks], I[b, :ks]
        Pr = np.empty((len(a), ks, ks))
        for s in range(0, len(a), 20000):
            sl = slice(s, s + 20000)
            p = q[a[sl], :ks, None] * q[b[sl], None, :ks] * Wf[ia[sl, :, None], ib[sl, None, :]]
            Pr[sl] = p / np.maximum(p.sum((1, 2), keepdims=True), 1e-30)
        return ia, ib, Pr

    def excl(self, a_h=1.0, a_x=None, Ts=1.0, ks=8, a_u=1.0):
        """-> (Wf, lw_set, Pself, a_h, ks): dense in-set log-weight (incl. own rows) and own pair posteriors."""
        Wf = self.Wf(a_u); lw = np.zeros((N, N)); Pself = None; self._ul = self.ulog(a_u) if self.cap else None
        if a_h:
            ia, ib, Pself = self._set_post(self.I, self.L, self.pairs, Wf, Ts, ks); lw += a_h * accum_logw(ia, ib, Pself)
        if self.extra is not None:
            ax = a_h if a_x is None else a_x
            if ax:
                ja, jb, Px = self._set_post(*self.extra, Wf, Ts, ks); lw += ax * accum_logw(ja, jb, Px)
        return Wf, lw, Pself, a_h, ks

    def pred(self, ex, T=1.0, trow=None, M=None, stats=False, chunk=4000):
        """E[M] per row. trow: per-image predictive temperature (multiplies T). stats: also pair-posterior entropy,
        variance of M and top pair mass."""
        Wf, lw_set, Pself, a_h, ks = ex; M = self.M if M is None else M
        L = lognorm(self.L)
        L = L / (T * (trow[:, None] if trow is not None else 1.0))
        q = np.exp(L - L.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        a, b = self.pairs[:, 0], self.pairs[:, 1]; n = len(a); out = np.zeros(n)
        if stats: H = np.zeros(n); V = np.zeros(n); TOP = np.zeros(n)
        for s in range(0, n, chunk):
            sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = self.I[sa], self.I[sb]
            lw = lw_set[i1[:, :, None], i2[:, None, :]].copy()
            if Pself is not None:
                lw[:, :ks, :ks] -= a_h * np.log(np.clip(1 - Pself[s:s+chunk], 1e-6, 1))
            if self.cap:
                ix = (i1[:, :, None], i2[:, None, :])
                w = self.base[ix] * np.exp(np.maximum(self._ul[ix] + lw, -self.cap)) * q[sa][:, :, None] * q[sb][:, None, :]
            else:
                w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(lw) * q[sa][:, :, None] * q[sb][:, None, :]
            w /= np.maximum(w.sum((1, 2), keepdims=True), 1e-300); Mm = M[i1[:, :, None], i2[:, None, :]]
            m1 = (w * Mm).sum((1, 2)); out[s:s+chunk] = m1
            if stats:
                H[s:s+chunk] = -(w * np.log(np.clip(w, 1e-300, 1))).sum((1, 2))
                V[s:s+chunk] = np.maximum((w * Mm ** 2).sum((1, 2)) - m1 ** 2, 0); TOP[s:s+chunk] = w.reshape(len(sa), -1).max(1)
        out = np.clip(out, 0, 10)
        return (out, dict(H=H, V=V, TOP=TOP)) if stats else out


def held_env(ptag, Mh, ku=8, Tu=1.0):
    from t13_erran import load
    d = load(['tmpl12'])
    zh = np.load(P('probs', f'{ptag}_unl_top32.npz')); zt = np.load(P('probs', f'{ptag}_test_top32.npz'))
    base = base_mask(); unl = unl_logw(P('out', 'pseudo3', 'v3_noheld_top.npz'), base, True, k=ku, T=Tu)
    It, Lt = zt['idx'].astype(np.int64), zt['logp'].astype(np.float64)
    e = Env(np.load(Mh).astype(np.float64), base, unl, zh['idx'].astype(np.int64), zh['logp'].astype(np.float64), d['pl'],
            extra=(It, Lt, d['tp']))
    e.y = d['y']; e.tl, e.tc = d['tl'], d['tc']
    return e


def test_env(ptag, M, ku=8, Tu=1.0):
    from pipeline import test_pairs
    zt = np.load(P('probs', f'{ptag}_test_top32.npz')); tp, _ = test_pairs()
    base = base_mask(); unl = unl_logw(P('out', 'pseudo3', 'v3_top.npz'), base, False, k=ku, T=Tu)
    return Env(np.load(M).astype(np.float64), base, unl, zt['idx'].astype(np.int64), zt['logp'].astype(np.float64), tp)


def hs(e): return f'{np.sqrt(e.mean()):.4f} ({np.sqrt(e[0::2].mean()):.4f}/{np.sqrt(e[1::2].mean()):.4f})'
def dss(e, e0): de = e - e0; return f'dSSE {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f})'


def parse_base(s):
    f = [float(x) for x in s.split(':')]
    return dict(a_h=f[0], a_x=f[0], Ts=f[1], ks=int(f[2]), a_u=f[3] if len(f) > 3 else 1.0), (f[4] if len(f) > 4 else 1.0)


def p1_bins(L, edges=BINS, la=False):
    Ln = lognorm(L); p1 = np.exp(Ln[:, 0]); b = np.searchsorted(edges, p1, side='right')
    if la:   # split non-top bins by "two-way" confusion: top-2 holds > 80% of the non-top-1 mass
        p2 = np.exp(Ln[:, 1]); two = p2 / np.maximum(1 - p1, 1e-12) > 0.8
        b = b * 2 + (two & (b < len(edges))).astype(int)
    return b


def fit_trow(env, ex, bins, rows_fit, grid=(0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, 2.8), sweeps=1, T=1.0):
    """Coordinate descent of per-bin temperatures on SSE of rows `rows_fit` (images keep their own bin)."""
    nb = bins.max() + 1; tb = np.ones(nb); y = env.y
    sse = lambda tb_: ((env.pred(ex, T, tb_[bins]) - y)[rows_fit] ** 2).sum()
    cur = sse(tb)
    for _ in range(sweeps):
        for k in range(nb):
            if not (bins == k).any(): continue
            best = (cur, tb[k])
            for t in grid:
                t2 = tb.copy(); t2[k] = t; v = sse(t2)
                if v < best[0] - 1e-9: best = (v, t)
            cur, tb[k] = best
    return tb


def shrink_fit(p, t, y, groups, rows):
    """Per-group weight w in [0,1] of p + w (t - p) minimising SSE on `rows`."""
    w = np.zeros(groups.max() + 1)
    for k in range(len(w)):
        m = rows & (groups == k); dt = (t - p)[m]
        if m.sum() > 20 and (dt ** 2).sum() > 0: w[k] = np.clip((dt * (y - p)[m]).sum() / (dt ** 2).sum(), 0, 1)
    return w


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode')
    ap.add_argument('--ptag', default='tmpl20'); ap.add_argument('--Mh', default=P('out', 't25', 'nh_h10_M.npy'))
    ap.add_argument('--M', default=P('out', 't25', 'all_h10_M.npy')); ap.add_argument('--tag', default='tmpl29')
    ap.add_argument('--grid', default=''); ap.add_argument('--base', default='0.8:1.0:8:1.0'); ap.add_argument('--ku', type=int, default=8); ap.add_argument('--Tu', type=float, default=1.0)
    ap.add_argument('--ufloor', type=float, default=None); ap.add_argument('--cap', type=float, default=None)
    ap.add_argument('--la', type=int, default=0); ap.add_argument('--trow', default=None, help='json with per-bin temps for build')
    g = ap.parse_args()
    if g.mode != 'build':
        env = held_env(g.ptag, g.Mh, g.ku, g.Tu); y = env.y; n = len(y)
        t0 = time.time(); ex0 = env.excl(0.8, 0.8, 1.0, 8, 1.0); p0 = env.pred(ex0); e0 = (p0 - y) ** 2   # tmpl26 reference (no floor/cap)
        env.ufloor, env.cap = g.ufloor, g.cap
        f26 = os.path.join(OUT, 'p26_held.npy')            # true tmpl26 held predictions (default env), reference for every dSSE
        if os.path.exists(f26): p0 = np.load(f26); e0 = (p0 - y) ** 2
        h1 = np.zeros(n, bool); h1[0::2] = True; h2 = ~h1
        print(f'{g.ptag} Mh={os.path.basename(g.Mh)} ku {g.ku} Tu {g.Tu} ufloor {g.ufloor} cap {g.cap}; tmpl26 reference (out/t29/p26_held.npy): held {hs(e0)} [{time.time() - t0:.0f}s]', flush=True)
    if g.mode == 'grid':
        for c in g.grid.split(','):
            f = c.split(':'); a_h, a_x, Ts, ks = float(f[0]), float(f[1]), float(f[2]), int(f[3])
            a_u = float(f[4]) if len(f) > 4 else 1.0; T = float(f[5]) if len(f) > 5 else 1.0
            t0 = time.time(); e = (env.pred(env.excl(a_h, a_x, Ts, ks, a_u), T) - y) ** 2
            print(f'a_h {a_h} a_x {a_x} T_s {Ts} ks {ks} a_u {a_u} T {T}: held {hs(e)} {dss(e, e0)} [{time.time() - t0:.0f}s]', flush=True)
    elif g.mode == 'trow':
        kw, T = parse_base(g.base); ex = env.excl(**kw); pb = env.pred(ex, T); eb = (pb - y) ** 2
        print(f'base {g.base}: held {hs(eb)} {dss(eb, e0)}', flush=True)
        for la in (0, 1):
            for edges in (BINS, np.array([0.9, 0.99, 0.999])):
                bins = p1_bins(env.L, edges, la)
                tA = fit_trow(env, ex, bins, h1, T=T); tB = fit_trow(env, ex, bins, h2, T=T)   # fit on one half, apply to the other
                pA = env.pred(ex, T, tB[bins]); pB = env.pred(ex, T, tA[bins])
                pc = np.where(h1, pA, pB); e = (pc - y) ** 2
                tF = fit_trow(env, ex, bins, np.ones(n, bool), T=T); eF = (env.pred(ex, T, tF[bins]) - y) ** 2
                print(f'la {la} edges {edges.tolist()}: cross-fit held {hs(e)} {dss(e, e0)} | vs base {dss(e, eb)} | '
                      f'fit-h1 {np.round(tA, 2).tolist()} fit-h2 {np.round(tB, 2).tolist()} | in-sample all {dss(eF, e0)} tF {np.round(tF, 2).tolist()} '
                      f'| img counts {np.bincount(bins, minlength=len(tF)).tolist()}', flush=True)
    elif g.mode == 'shrink':
        kw, T = parse_base(g.base); ex = env.excl(**kw); pb, st = env.pred(ex, T, stats=True); eb = (pb - y) ** 2
        print(f'base {g.base}: held {hs(eb)} {dss(eb, e0)}', flush=True)
        M = env.M; Mc = np.clip(M, 0.05, 9.95); lg = np.log(Mc / (10 - Mc)); s = lg.mean(1)
        Ms = 10 / (1 + np.exp(-(s[:, None] - s[None, :])))                    # per-species mean-strength (BT) matrix
        tgts = {'five': np.full(n, 5.0), 'BT': env.pred(ex, T, M=Ms)}
        for lam in (0.5,):
            tgts[f'mix{lam}'] = env.pred(ex, T, M=(1 - lam) * M + lam * Ms)
        tgts['T2'] = env.pred(ex, 2.0 * T)
        for key in ('H', 'V'):
            v = st[key]
            for nb in (4, 8):
                hi = v > np.percentile(v, 50)                                         # only the uncertain half gets bins
                qs = np.percentile(v[hi], np.linspace(0, 100, nb + 1)[1:-1]); grp = np.where(hi, 1 + np.searchsorted(qs, v), 0)
                for tn, t in tgts.items():
                    wA = shrink_fit(pb, t, y, grp, h1); wB = shrink_fit(pb, t, y, grp, h2)
                    w = np.where(h1, wB[grp], wA[grp]); pc = pb + w * (t - pb); e = (pc - y) ** 2
                    print(f'{key} nb {nb} target {tn:7s}: cross-fit {hs(e)} {dss(e, e0)} | vs base {dss(e, eb)} | w(h1) {np.round(wA, 2).tolist()} w(h2) {np.round(wB, 2).tolist()}', flush=True)
    elif g.mode == 'order':
        pl = env.pairs; tl, tc = env.tl, env.tc; ok = (tc[pl[:, 0]] > 0.99) & (tc[pl[:, 1]] > 0.99)
        print('held rows with confident pseudo-truth: t1<t2 frac %.4f (n %d), t1==t2 %d' % ((tl[pl[ok, 0]] < tl[pl[ok, 1]]).mean(), ok.sum(), (tl[pl[ok, 0]] == tl[pl[ok, 1]]).sum()))
        tp = env.extra[2]; It = env.extra[0]; t1, t2 = It[tp[:, 0], 0], It[tp[:, 1], 0]
        print('test rows top-1 pair: id1<id2 frac %.4f, id1==id2 %d' % ((t1 < t2).mean(), (t1 == t2).sum()))
        # mass of q_a x q_b on forbidden pairs (order / labeled-train duplicate), held + test
        for nm, (I, L, pp) in (('held', (env.I, env.L, pl)), ('test', env.extra)):
            q = np.exp(lognorm(L)); a, b = pp[:, 0], pp[:, 1]; fo = np.zeros(len(a)); fl = np.zeros(len(a))
            tri = np.triu(np.ones((N, N), bool), 1)
            for s in range(0, len(a), 4000):
                sl = slice(s, s + 4000); i1, i2 = I[a[sl]], I[b[sl]]; w = q[a[sl]][:, :, None] * q[b[sl]][:, None, :]
                fo[sl] = (w * ~tri[i1[:, :, None], i2[:, None, :]]).sum((1, 2))
                fl[sl] = (w * (tri & ~env.base)[i1[:, :, None], i2[:, None, :]]).sum((1, 2))
            print(f'{nm}: prior mass on order-forbidden pairs mean {fo.mean():.4f} (rows > 0.05: {(fo > 0.05).sum()}), on labeled-duplicate pairs mean {fl.mean():.5f} (rows > 0.05: {(fl > 0.05).sum()})')
    elif g.mode == 'build':
        import pandas as pd
        kw, T = parse_base(g.base); env = test_env(g.ptag, g.M, g.ku, g.Tu); env.ufloor, env.cap = g.ufloor, g.cap
        trow = None
        if g.trow:
            j = json.load(open(g.trow)); trow = np.array(j['t'])[p1_bins(env.L, np.array(j['edges']), j.get('la', 0))]
        ex = env.excl(kw['a_x'], None, kw['Ts'], kw['ks'], kw['a_u'])    # test rows are the in-set (weight a_x)
        p = env.pred(ex, T, trow)
        r26 = pd.read_csv(P('submissions', 'tgap_tmpl26.csv'))
        ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p
        assert (ss.iloc[:, 0].values == r26.iloc[:, 0].values).all() and len(ss) == len(r26) == 80000
        out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False)
        dd = p - r26.result.values
        print(out, 'rows %d mean %.4f; rms diff vs tmpl26 %.4f max %.3f' % (len(p), p.mean(), np.sqrt((dd ** 2).mean()), np.abs(dd).max()))
    print('T29_DONE')
