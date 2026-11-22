"""t13: iterated (cavity / mean-field) in-set pair exclusion.
tgap_lib.predict_soft_x computes every row's in-set pair posterior P_r from its own prior and the fixed mask only, then
excludes sum_r a_s log(1-P_r). Here P_r is recomputed with the exclusions of all OTHER rows (cavity), damped, `iters` times.
  python t13_iter.py held --iters 0,1,2,4 [--damp 0.5] [--a_s 1.0] [--T 1.0]
iters 0 == predict_soft_x exactly."""
import os, sys
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np
from pipeline import N
from softmask import softmax_T, accum_logw


def predict_iter(M, logw_fixed, I, L, pairs, T=1.0, alpha_s=1.0, ks=8, extra=None, iters=0, damp=0.5, chunk=4000, verbose=False):
    Wf = np.exp(logw_fixed)
    rows = [(I, L, pairs)] + ([extra] if extra is not None else [])
    # stacked set rows: candidate ids (n,ks) for both sides, prior products, own posterior
    IA, IB, PR, Q = [], [], [], []
    for (I_, L_, pr) in rows:
        q = softmax_T(L_.astype(np.float64), T); a, b = pr[:, 0], pr[:, 1]
        ia, ib = I_[a, :ks], I_[b, :ks]; IA.append(ia); IB.append(ib); Q.append(q[a, :ks, None] * q[b, None, :ks])
    IA = np.concatenate(IA); IB = np.concatenate(IB); Q = np.concatenate(Q); W0 = Wf[IA[:, :, None], IB[:, None, :]]
    P = Q * W0; P /= np.maximum(P.sum((1, 2), keepdims=True), 1e-30)
    lw = alpha_s * accum_logw(IA, IB, P)
    for it in range(iters):
        own = alpha_s * np.log(np.clip(1 - P, 1e-6, 1))
        Pn = Q * W0 * np.exp(lw[IA[:, :, None], IB[:, None, :]] - own); Pn /= np.maximum(Pn.sum((1, 2), keepdims=True), 1e-30)
        P2 = damp * P + (1 - damp) * Pn
        if verbose: print(f'  iter {it}: mean |dP| {np.abs(P2 - P).sum((1, 2)).mean():.5f}', flush=True)
        P = P2; lw = alpha_s * accum_logw(IA, IB, P)
    n = len(pairs); Pself = P[:n]
    q = softmax_T(L.astype(np.float64), T); a, b = pairs[:, 0], pairs[:, 1]; out = np.zeros(n)
    for s in range(0, n, chunk):
        sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = I[sa], I[sb]
        l = lw[i1[:, :, None], i2[:, None, :]].copy()
        l[:, :ks, :ks] -= alpha_s * np.log(np.clip(1 - Pself[s:s+chunk], 1e-6, 1))
        w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(l)
        num = np.einsum('ni,nij,nj->n', q[sa], w * M[i1[:, :, None], i2[:, None, :]], q[sb])
        den = np.einsum('ni,nij,nj->n', q[sa], w, q[sb])
        out[s:s+chunk] = num / np.maximum(den, 1e-300)
    return np.clip(out, 0, 10)


if __name__ == '__main__':
    from t13_erran import load, hs
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--tags', default='tmpl12')
    ap.add_argument('--iters', default='0,1,2,4'); ap.add_argument('--damp', type=float, default=0.5)
    ap.add_argument('--a_s', default='1.0'); ap.add_argument('--T', default='1.0'); ap.add_argument('--ks', type=int, default=8)
    g = ap.parse_args(); d = load(g.tags.split(',')); y = d['y']; base = None
    for T in [float(t) for t in g.T.split(',')]:
        for a_s in [float(x) for x in g.a_s.split(',')]:
            for it in [int(x) for x in g.iters.split(',')]:
                p = predict_iter(d['M'], d['lu'], d['Ih'], d['Lh'], d['pl'], T, a_s, g.ks, extra=(d['It'], d['Lt'], d['tp']), iters=it, damp=g.damp)
                if base is None: base = p
                dl = (p - y) ** 2 - (base - y) ** 2; o = np.argsort(dl)
                print(f'T {T} a_s {a_s} iters {it} damp {g.damp} ks {g.ks}: {hs(p, y)}  dSSE vs first {dl.sum():+.1f} (best3 {dl[o[:3]].round(1)} worst3 {dl[o[-3:]].round(1)})', flush=True)
