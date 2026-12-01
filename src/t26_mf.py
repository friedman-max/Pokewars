"""t26 B: in-set mean-field iterations of the soft pair exclusion on held (tgap_lib.predict_soft_x generalised).
predict_soft_xi(..., iters=1, T_s=None) == tgap_lib.predict_soft_x exactly. iters > 1: every set's (held rows and the extra test rows)
in-set pair posteriors are recomputed under the current exclusion weights minus their own contribution (softmask.predict_soft iters logic,
applied jointly to the held set and the extra set).
  python -I t26_mf.py --tag tmpl20 --M ../out/t25/nh_h10_M.npy --grid "1:1.0:8,2:1.0:8,..."   (iters:alpha_s:ks[:T_s[:damp]])
Prints held RMSE (halves) and dSSE vs the default (iters 1, alpha 1, ks 8)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P, N
from softmask import softmax_T, accum_logw


def _post(I, L, pairs, valid_fn, T, ks):
    q = softmax_T(L.astype(np.float64), T); a, b = pairs[:, 0], pairs[:, 1]; ia, ib = I[a, :ks], I[b, :ks]
    Pr = np.empty((len(a), ks, ks))
    for s in range(0, len(a), 20000):
        sl = slice(s, s + 20000)
        p = q[a[sl], :ks, None] * q[b[sl], None, :ks] * valid_fn(ia[sl], ib[sl], sl)
        Pr[sl] = p / np.maximum(p.sum((1, 2), keepdims=True), 1e-30)
    return ia, ib, Pr


def predict_soft_xi(M, logw_fixed, I, L, pairs, T=1.0, alpha_s=1.0, ks=8, extra=None, iters=1, T_s=None, damp=0.0, chunk=4000):
    Wf = np.exp(logw_fixed); q = softmax_T(L.astype(np.float64), T); Ts = T_s or T
    sets = [(I, L, pairs)] + ([extra] if extra is not None else [])
    lw_set = np.zeros((N, N)); Ps = [None] * len(sets)
    if alpha_s:
        for it in range(iters):
            new = []
            for k, (I_, L_, p_) in enumerate(sets):
                if it == 0: fn = lambda ia, ib, sl: Wf[ia[:, :, None], ib[:, None, :]]
                else:
                    Pk = Ps[k]
                    fn = lambda ia, ib, sl, Pk=Pk: Wf[ia[:, :, None], ib[:, None, :]] * np.exp(
                        lw_set[ia[:, :, None], ib[:, None, :]] - alpha_s * np.log(np.clip(1 - Pk[sl], 1e-6, 1)))
                new.append(_post(I_, L_, p_, fn, Ts, ks))
            if it and damp: Ps = [damp * o + (1 - damp) * x[2] for o, x in zip(Ps, new)]   # damped posterior update
            else: Ps = [x[2] for x in new]
            lw_set = np.zeros((N, N))
            for (ia, ib, _), Pr in zip(new, Ps): lw_set += alpha_s * accum_logw(ia, ib, Pr)
    Pself = Ps[0]
    a, b = pairs[:, 0], pairs[:, 1]; out = np.zeros(len(pairs))
    for s in range(0, len(pairs), chunk):
        sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = I[sa], I[sb]
        lw = lw_set[i1[:, :, None], i2[:, None, :]].copy()
        if Pself is not None:
            lw[:, :ks, :ks] -= alpha_s * np.log(np.clip(1 - Pself[s:s+chunk], 1e-6, 1))
        w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(lw)
        num = np.einsum('ni,nij,nj->n', q[sa], w * M[i1[:, :, None], i2[:, None, :]], q[sb])
        den = np.einsum('ni,nij,nj->n', q[sa], w, q[sb])
        out[s:s+chunk] = num / np.maximum(den, 1e-300)
    return np.clip(out, 0, 10)


if __name__ == '__main__':
    from t13_erran import load
    from tgap_lib import predict_soft_x
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', default='tmpl20'); ap.add_argument('--M', default=P('out', 't25', 'nh_h10_M.npy'))
    ap.add_argument('--grid', default='1:1.0:8,2:1.0:8,3:1.0:8'); ap.add_argument('--check', type=int, default=1)
    g = ap.parse_args(); d = load(['tmpl12'])
    zh = np.load(P('probs', f'{g.tag}_unl_top32.npz')); zt = np.load(P('probs', f'{g.tag}_test_top32.npz'))
    Ih, Lh, It, Lt = zh['idx'].astype(np.int64), zh['logp'], zt['idx'].astype(np.int64), zt['logp']
    M = np.load(g.M).astype(np.float64); y = d['y']; ex = (It, Lt, d['tp'])
    t0 = time.time(); p0 = predict_soft_xi(M, d['lu'], Ih, Lh, d['pl'], 1.0, 1.0, 8, ex); e0 = (p0 - y) ** 2
    hs = lambda e: f'{np.sqrt(e.mean()):.4f} ({np.sqrt(e[0::2].mean()):.4f}/{np.sqrt(e[1::2].mean()):.4f})'
    print(f'{g.tag} M={os.path.basename(g.M)} default it1 a1 ks8: held {hs(e0)} [{time.time() - t0:.0f}s]', flush=True)
    if g.check:
        pr = predict_soft_x(M, d['lu'], Ih, Lh, d['pl'], 1.0, 1.0, 8, extra=ex); print('check vs tgap_lib.predict_soft_x max abs diff %.2e' % np.abs(pr - p0).max(), flush=True)
    for c in g.grid.split(','):
        f = c.split(':'); it, a_, ks = int(f[0]), float(f[1]), int(f[2]); ts = float(f[3]) if len(f) > 3 and f[3] else None; dm = float(f[4]) if len(f) > 4 else 0.0
        t0 = time.time(); p = predict_soft_xi(M, d['lu'], Ih, Lh, d['pl'], 1.0, a_, ks, ex, iters=it, T_s=ts, damp=dm); e = (p - y) ** 2; de = e - e0
        print(f'iters {it} alpha_s {a_} ks {ks} T_s {ts} damp {dm}: held {hs(e)} dSSE {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f}) [{time.time() - t0:.0f}s]', flush=True)
    print('MF_DONE')
