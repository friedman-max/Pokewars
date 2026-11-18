"""Soft pair exclusion (library). Class pairs never repeat across labeled train, unlabeled train and test.
Instead of a hard allowed-mask, each pair (i,j) gets weight
    W[i,j] = base[i,j] * prod_r (1 - P_r(i,j))^alpha
where base = (i<j and not a labeled pair) and P_r is the posterior pair distribution of another battle r:
  * unlabeled-train rows: from top-k pseudo beliefs (softpseudo.py), optionally times the battle likelihood;
  * other rows of the same eval/test set: from their own (pooled, tempered) posteriors.
A row's own contribution is divided back out when predicting that row.
Memory: only 1025x1025 matrices and (n,k,k) small arrays."""
import numpy as np, pandas as pd
from pipeline import P, N, held

def base_mask():
    tr = pd.read_csv(P('data', 'train.csv'), usecols=['pokemon_id1', 'pokemon_id2']).dropna()
    m = np.triu(np.ones((N, N), bool), 1); m[tr.pokemon_id1.values.astype(int) - 1, tr.pokemon_id2.values.astype(int) - 1] = False
    return m

def pair_post(ia, qa, ib, qb, valid, lik=None):
    """Posterior over (ia x ib) pairs per row: qa_i qb_j valid_ij [lik_ij], normalised. Shapes (n,k),(n,k) -> (n,k,k)."""
    p = qa[:, :, None] * qb[:, None, :] * valid[ia[:, :, None], ib[:, None, :]]
    if lik is not None: p = p * lik
    return p / np.maximum(p.sum((1, 2), keepdims=True), 1e-30)

def accum_logw(ia, ib, Pr, clip=1e-6):
    """sum_r log(1 - P_r(i,j)) into a dense 1025x1025 matrix."""
    lw = np.zeros((N, N))
    v = np.log(np.clip(1 - Pr, clip, 1))
    np.add.at(lw, (np.broadcast_to(ia[:, :, None], Pr.shape).ravel(), np.broadcast_to(ib[:, None, :], Pr.shape).ravel()), v.ravel())
    return lw

def unl_rows(drop_held):
    tr = pd.read_csv(P('data', 'train.csv'), usecols=['noisy_image1', 'noisy_image2', 'pokemon_id1', 'result'])
    u = tr[tr.pokemon_id1.isna()]
    if drop_held: u = u.drop(index=held()[2])
    return u

def unl_logw(pz, valid, drop_held, k=8, M=None, sigma=0.4, lik_pow=1.0, T=1.0):
    """log W from unlabeled-train battles using softpseudo beliefs (top-k, renormalised; beliefs^(1/T)).
    If M is given, the pair posterior is multiplied by N(result; M_ij, sigma)^lik_pow."""
    z = np.load(pz, allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
    u = unl_rows(drop_held)
    a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2])
    I = z['idx'][:, :k].astype(np.int64); q = z['prob'][:, :k].astype(np.float64) ** (1 / T)
    ia, ib = I[a], I[b]
    lik = None
    if M is not None:
        y = u.result.values
        lik = np.exp(-lik_pow * (y[:, None, None] - M[ia[:, :, None], ib[:, None, :]]) ** 2 / (2 * sigma ** 2))
    Pr = pair_post(ia, q[a], ib, q[b], valid, lik)
    return accum_logw(ia, ib, Pr)

def hard_unl_logw(pz, drop_held, conf=0.99):
    """Baseline hard mask as a log-weight (-inf -> large negative)."""
    z = np.load(pz, allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
    u = unl_rows(drop_held)
    a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2])
    ok = np.minimum(z['conf'][a], z['conf'][b]) > conf
    lw = np.zeros((N, N)); lw[z['label'][a][ok], z['label'][b][ok]] = -50.0
    return lw

def softmax_T(L, T):
    q = np.exp((L - L.max(1, keepdims=True)) / T); return q / q.sum(1, keepdims=True)

def predict_soft(M, logw_fixed, I, L, pairs, T=0.75, alpha_s=1.0, ks=8, T_s=None, floor=0.0, chunk=4000, iters=1, return_q=False):
    """E[M] over pairs weighted by exp(logw_fixed) * prod_{other rows r in set} (1-P_r)^alpha_s.
    logw_fixed: log(base mask & unlabeled weights) with -inf for forbidden pairs (use np.log of base mask + unl logw).
    T_s: temperature used for the in-set pair posteriors (default T). floor: uniform mixing within top-32.
    iters>1: recompute in-set posteriors including the in-set weights (mean-field style)."""
    q = softmax_T(L, T)
    if floor: q = (1 - floor) * q + floor / q.shape[1]
    qs = softmax_T(L, T_s) if T_s else q
    a, b = pairs[:, 0], pairs[:, 1]
    Wf = np.exp(logw_fixed)
    ia, ib = I[a, :ks], I[b, :ks]
    lw_set = np.zeros((N, N)); Pself = None
    for it in range(iters):
        if alpha_s == 0: break
        # in-set pair posterior of every row, under the current weights (excluding own contribution)
        valid = Wf * np.exp(alpha_s * lw_set) if it else Wf
        Pr = np.empty((len(a), ks, ks))
        for s in range(0, len(a), 20000):
            sl = slice(s, s + 20000)
            v = valid[ia[sl, :, None], ib[sl, None, :]]
            if it: v = v / np.exp(alpha_s * np.log(np.clip(1 - Pself[sl], 1e-6, 1)))
            p = qs[a[sl], :ks, None] * qs[b[sl], None, :ks] * v
            Pr[sl] = p / np.maximum(p.sum((1, 2), keepdims=True), 1e-30)
        Pself = Pr; lw_set = accum_logw(ia, ib, Pr)
    out = np.zeros(len(pairs))
    for s in range(0, len(pairs), chunk):
        sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = I[sa], I[sb]
        lw = alpha_s * lw_set[i1[:, :, None], i2[:, None, :]]
        if alpha_s and Pself is not None:
            lw[:, :ks, :ks] -= alpha_s * np.log(np.clip(1 - Pself[s:s+chunk], 1e-6, 1))
        w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(lw)
        num = np.einsum('ni,nij,nj->n', q[sa], w * M[i1[:, :, None], i2[:, None, :]], q[sb])
        den = np.einsum('ni,nij,nj->n', q[sa], w, q[sb])
        out[s:s+chunk] = num / np.maximum(den, 1e-300)
    return np.clip(out, 0, 10)

def fast_pool(sources, weights, k=32):
    """Vectorised version of pipeline.pool (log-linear pooling; missing classes get the source's min logp).
    weights need not sum to 1 (acts as per-source inverse temperatures)."""
    n = sources[0][0].shape[0]; I = np.zeros((n, k), np.int64); L = np.zeros((n, k), np.float32)
    for s0 in range(0, n, 5000):
        sl = slice(s0, s0 + 5000)
        cand = np.concatenate([si[sl] for si, _ in sources], 1).astype(np.int64)
        cand.sort(1); dup = np.zeros_like(cand, bool); dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
        tot = np.zeros(cand.shape, np.float64)
        for (si, sl_), w in zip(sources, weights):
            si_, lp = si[sl].astype(np.int64), sl_[sl].astype(np.float64)
            eq = cand[:, :, None] == si_[:, None, :]
            val = np.where(eq.any(2), (eq * lp[:, None, :]).sum(2), lp.min(1, keepdims=True))
            tot += w * val
        tot[dup] = -np.inf
        o = np.argsort(-tot, 1)[:, :k]
        I[sl] = np.take_along_axis(cand, o, 1); L[sl] = np.take_along_axis(tot, o, 1)
    return I, L
