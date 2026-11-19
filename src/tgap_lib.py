"""Held<->test transfer helpers for the T-gap study (see tgap_held.py, tgap_submit.py).

* predict_soft_x: softmask.predict_soft (iters=1) where the in-set exclusion term is accumulated over the
  target rows PLUS optional extra rows (e.g. the 80k test battles when evaluating held battles, so that the
  held environment has the same exclusion pressure as test, where all unlabeled-train rows incl. held are excluded).
* gap_map: per-image temperature that quantile-maps a source's top-1 log-gap distribution onto a reference
  distribution (ranks preserved; only the confidence profile changes).
"""
import numpy as np
from pipeline import N
from softmask import softmax_T, accum_logw


def set_post(I, L, pairs, Wf, T, ks):
    """In-set pair posteriors (n,ks,ks) of rows `pairs` under fixed weights Wf, tempered with T."""
    q = softmax_T(L.astype(np.float64), T)
    a, b = pairs[:, 0], pairs[:, 1]; ia, ib = I[a, :ks], I[b, :ks]
    Pr = np.empty((len(a), ks, ks))
    for s in range(0, len(a), 20000):
        sl = slice(s, s + 20000)
        p = q[a[sl], :ks, None] * q[b[sl], None, :ks] * Wf[ia[sl, :, None], ib[sl, None, :]]
        Pr[sl] = p / np.maximum(p.sum((1, 2), keepdims=True), 1e-30)
    return ia, ib, Pr


def predict_soft_x(M, logw_fixed, I, L, pairs, T=1.0, alpha_s=0.5, ks=8, extra=None, alpha_x=None, chunk=4000):
    """extra: (I2, L2, pairs2) rows that only contribute to the exclusion term (tempered with the same T),
    weighted by alpha_x (default alpha_s)."""
    Wf = np.exp(logw_fixed); q = softmax_T(L.astype(np.float64), T)
    lw_set = np.zeros((N, N)); Pself = None
    if alpha_s:
        ia, ib, Pself = set_post(I, L, pairs, Wf, T, ks); lw_set += alpha_s * accum_logw(ia, ib, Pself)
    if extra is not None:
        ax = alpha_s if alpha_x is None else alpha_x
        if ax:
            ja, jb, Px = set_post(*extra, Wf, T, ks); lw_set += ax * accum_logw(ja, jb, Px)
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


def lognorm(L):
    L = L.astype(np.float64); m = L.max(1, keepdims=True)
    return L - (m + np.log(np.exp(L - m).sum(1, keepdims=True)))


def gap_map(L, ref_gap, qs=np.linspace(0, 100, 1001), floor=0.05):
    """Rescale each row's log-probs by a per-row factor so that its top-1 log-gap (L0-L1) is moved from its
    quantile in L's own gap distribution to the same quantile of `ref_gap`. Returns renormalised log-probs."""
    L = L.astype(np.float64); g = L[:, 0] - L[:, 1]
    src_q = np.percentile(g, qs); ref_q = np.percentile(ref_gap, qs)
    u = np.interp(g, src_q, qs); g2 = np.interp(u, qs, ref_q)
    s = np.clip(g2, floor, None) / np.clip(g, floor, None)     # multiplicative factor (= 1/T_row)
    return lognorm(L * s[:, None]).astype(np.float32), s


def p1_map(L, ref_L, qs=np.linspace(0, 100, 1001), iters=40):
    """Like gap_map but matches the distribution of top-1 probability (both renormalised over their top-k):
    each row gets the per-row factor s (log-probs * s, renormalised) whose top-1 log-prob equals the quantile of
    ref_L's top-1 log-probs at the row's own quantile. Ranks within and across rows are preserved."""
    L = lognorm(L); lp1 = L[:, 0]
    ref = lognorm(ref_L)[:, 0]; u = np.interp(lp1, np.percentile(lp1, qs), qs)
    tgt = np.minimum(np.interp(u, qs, np.percentile(ref, qs)), -1e-12)
    lo = np.full(len(L), -4.0); hi = np.full(len(L), 4.0)          # bisection on log s; top-1 prob increases with s
    for _ in range(iters):
        mid = (lo + hi) / 2; v = lognorm(L * np.exp(mid)[:, None])[:, 0]
        up = v < tgt; lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    s = np.exp((lo + hi) / 2)
    return lognorm(L * s[:, None]).astype(np.float32), s
