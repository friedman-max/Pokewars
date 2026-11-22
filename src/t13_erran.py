"""t13: error decomposition of the tmpl12 held replica (tgap2 held --tags tmpl12 --T 1 --a_s 1 --hpseudo v3_noheld_top).
  python t13_erran.py cache            -> out/t13/cache_<tags>.npz (pooled held/test posteriors)
  python t13_erran.py decomp [--truth F] decomposition + oracles (truth = full-mode pseudo labels; analysis only)
Pseudo-truth (default out/pseudo3/v3_top.npz) uses held battle results -> analysis only, never for fitting."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, argparse, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import P, held, rmse, test_pairs
from tgap_lib import predict_soft_x, lognorm

OUT = P('out', 't13'); os.makedirs(OUT, exist_ok=True)


def cache_path(tags): return os.path.join(OUT, 'cache_' + '_'.join(tags) + '.npz')


def build_cache(tags, params=None):
    from pool2 import load_sources, combine
    from tgap2 import load_params, mapped_test
    hs, hn = load_sources(tags, 'held'); ts, _ = load_sources(tags, 'test')
    prm = load_params(tags, params); tsm, done = mapped_test(tags, hs, ts, 'auto', 0.03); print('mapped', done)
    It, Lt = combine(tsm, 'loglin', prm); Ih, Lh = combine(hs, 'loglin', prm); tp, _ = test_pairs()
    np.savez(cache_path(tags), Ih=Ih, Lh=Lh, It=It, Lt=Lt, tp=tp, hn=hn)


def held_lu(hpseudo=None):
    from softmask import base_mask, unl_logw
    base = base_mask()
    return np.where(base, 0.0, -np.inf) + unl_logw(hpseudo or P('out', 'pseudo3', 'v3_noheld_top.npz'), base, True, k=8)


def load(tags, truth=None, M=None, hpseudo=None):
    z = np.load(cache_path(tags), allow_pickle=True); d = {k: z[k] for k in z.files}
    d['M'] = np.load(M or P('out', 'mat2', 'fin_nh_ens_M.npy')).astype(np.float64)
    d['lu'] = held_lu(hpseudo)
    pl, y, rows = held(); d.update(pl=pl, y=y, rows=rows)
    ps = np.load(truth or P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(ps['names'])}
    s = np.array([pos[n] for n in d['hn']]); d['tl'] = ps['label'][s].astype(np.int64); d['tc'] = ps['conf'][s]
    return d


def run(d, Ih=None, Lh=None, T=1.0, a_s=1.0, M=None, lu=None):
    Ih = d['Ih'] if Ih is None else Ih; Lh = d['Lh'] if Lh is None else Lh
    return predict_soft_x(d['M'] if M is None else M, d['lu'] if lu is None else lu, Ih, Lh, d['pl'], T, a_s, 8,
                          extra=(d['It'], d['Lt'], d['tp']))


def fix(d, imgs, Ih=None, Lh=None):
    """Images `imgs` -> one-hot posterior on their pseudo-true class (other top-k slots kept as dummies at -60)."""
    I = (d['Ih'] if Ih is None else Ih).copy(); L = (d['Lh'] if Lh is None else Lh).copy()
    I[imgs, 0] = d['tl'][imgs]; I[imgs, 1:] = (d['tl'][imgs, None] + np.arange(1, I.shape[1])[None]) % 1025
    L[imgs, 0] = 0.0; L[imgs, 1:] = -60.0
    return I, L


def swapfix(d, imgs):
    """Move the true class to rank 0 by swapping it with the top-1 (keeps the posterior shape / confidence)."""
    I = d['Ih'].copy(); L = d['Lh'].copy()
    for i in imgs:
        j = np.where(I[i] == d['tl'][i])[0]
        if len(j) == 0: I[i, -1] = d['tl'][i]; j = [I.shape[1] - 1]
        I[i, [0, j[0]]] = I[i, [j[0], 0]]
    return I, L


def hs(p, y):
    h0, h1 = slice(0, None, 2), slice(1, None, 2)
    return f'{rmse(p, y):.4f} ({rmse(p[h0], y[h0]):.4f}/{rmse(p[h1], y[h1]):.4f})'


def decomp(d, T=1.0):
    y, pl, M = d['y'], d['pl'], d['M']; a, b = pl[:, 0], pl[:, 1]; n = len(y)
    p = run(d, T=T); SSE = ((p - y) ** 2).sum(); print('baseline held', hs(p, y), flush=True)
    tl, tc, Ih, Lh = d['tl'], d['tc'], d['Ih'], d['Lh']
    cor = Ih[:, 0] == tl; tok = tc > 0.99; p1 = np.exp(lognorm(Lh)[:, 0])
    print(f'images {len(tl)}: top1==truth {cor.mean():.4f}; truth conf>0.99 {tok.mean():.4f}; acc on those {cor[tok].mean():.4f}; '
          f'wrong {int((~cor).sum())} (of which truth-conf>0.99 {int((~cor & tok).sum())})')
    nc = cor[a].astype(int) + cor[b]; rok = tok[a] & tok[b]
    cat = np.where(nc == 2, 'both_ok', np.where(nc == 1, 'one_wrong', 'both_wrong'))
    for c in ['both_ok', 'one_wrong', 'both_wrong']:
        m = cat == c; e = (p - y)[m] ** 2
        print(f'  {c:10s} n={m.sum():6d} ({m.mean()*100:5.2f}%) rmse_in {np.sqrt(e.mean()):.4f} share SSE {e.sum()/SSE*100:5.1f}% MSE contrib {e.sum()/n:.4f}')
    m = cat == 'both_ok'; t1, t2 = tl[a[m]], tl[b[m]]
    print('  both_ok order t1<t2 frac', (t1 < t2).mean())
    mt = M[t1, t2]; e_mat = mt - y[m]; e_post = p[m] - mt
    print(f'  both_ok: rmse(M_true-y) {np.sqrt((e_mat**2).mean()):.4f} rmse(p-M_true) {np.sqrt((e_post**2).mean()):.4f}'
          f' | MSE contrib over all n: matrix {(e_mat**2).sum()/n:.4f} spread {(e_post**2).sum()/n:.4f} cross {2*(e_mat*e_post).sum()/n:.4f}')
    # binomial noise floor if result = 10*wins/2048
    q = y / 10; print(f'  noise floor if result~Bin(2048): rmse {np.sqrt(np.mean(100 * q * (1 - q) / 2048)):.4f}; '
                     f'frac y in {{0,10}} {np.mean((y == 0) | (y == 10)):.3f}')
    # error by p1 bins of the wrong images' rows
    for c in ['one_wrong', 'both_wrong']:
        mm = cat == c; print(f'  {c} mean signed err {(p - y)[mm].mean():.3f}')
    w = np.where(~cor)[0]
    print('  wrong images p1 quantiles', np.percentile(p1[w], [10, 25, 50, 75, 90]).round(3), ' rank of truth:',
          np.bincount(np.array([np.where(Ih[i] == tl[i])[0][0] if (Ih[i] == tl[i]).any() else 32 for i in w]), minlength=33)[:8], '...')
    # oracles
    res = {}
    def go(name, I, L, **kw):
        q_ = run(d, I, L, T=T, **kw); res[name] = q_; print(f'  {name:46s} {hs(q_, y)}', flush=True); return q_
    allimg = np.arange(len(tl))
    go('oracle IDs one-hot (all images, T kept)', *fix(d, allimg))
    go('oracle swap true->top1 for wrong images', *swapfix(d, np.where(~cor)[0]))
    go('swap for wrong images with truth conf>0.99', *swapfix(d, np.where(~cor & tok)[0]))
    # perfect matrix at the true pairs (each held pair is unique), recognition as is
    Mp = M.copy(); Mp[tl[a], tl[b]] = y; Mp[tl[b], tl[a]] = 10 - y
    go('oracle matrix (M[true pair]=y), IDs as is', d['Ih'], d['Lh'], M=Mp)
    go('oracle matrix + oracle IDs', *fix(d, allimg), M=Mp)
    for Tt in (0.7, 0.85, 1.15):
        q_ = run(d, T=Tt); print(f'  T {Tt}: {hs(q_, y)}')
    np.savez(os.path.join(OUT, 'decomp.npz'), p=p, cat=cat, **res)
    return p, cat


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--tags', default='tmpl12')
    ap.add_argument('--truth', default=None); ap.add_argument('--M', default=None); ap.add_argument('--T', type=float, default=1.0)
    g = ap.parse_args(); tags = g.tags.split(',')
    if g.mode == 'cache': build_cache(tags)
    elif g.mode == 'decomp': decomp(load(tags, g.truth, g.M), g.T)


def predict_mv(M, logw_fixed, I, L, pairs, T=1.0, alpha_s=1.0, ks=8, extra=None, chunk=4000):
    """predict_soft_x that also returns the posterior variance of M over the pair posterior, and the posterior mass
    of the top pair."""
    from softmask import softmax_T, accum_logw
    from tgap_lib import set_post
    from pipeline import N
    Wf = np.exp(logw_fixed); q = softmax_T(L.astype(np.float64), T)
    ia, ib, Pself = set_post(I, L, pairs, Wf, T, ks); lw_set = alpha_s * accum_logw(ia, ib, Pself)
    if extra is not None:
        ja, jb, Px = set_post(*extra, Wf, T, ks); lw_set += alpha_s * accum_logw(ja, jb, Px)
    a, b = pairs[:, 0], pairs[:, 1]; mu = np.zeros(len(pairs)); var = np.zeros(len(pairs)); top = np.zeros(len(pairs))
    for s in range(0, len(pairs), chunk):
        sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = I[sa], I[sb]
        lw = lw_set[i1[:, :, None], i2[:, None, :]].copy()
        lw[:, :ks, :ks] -= alpha_s * np.log(np.clip(1 - Pself[s:s+chunk], 1e-6, 1))
        w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(lw) * q[sa][:, :, None] * q[sb][:, None, :]
        w /= np.maximum(w.sum((1, 2), keepdims=True), 1e-300); Mm = M[i1[:, :, None], i2[:, None, :]]
        m1 = (w * Mm).sum((1, 2)); mu[s:s+chunk] = m1; var[s:s+chunk] = np.maximum((w * Mm ** 2).sum((1, 2)) - m1 ** 2, 0)
        top[s:s+chunk] = w.reshape(len(sa), -1).max(1)
    return np.clip(mu, 0, 10), var, top
