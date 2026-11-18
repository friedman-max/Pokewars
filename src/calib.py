"""Output-level calibration of the per-battle prediction.

The pipeline predicts E[M] under the pair posterior P(i,j) ~ q1_i q2_j w_ij. Here we also compute summary
features of that posterior (variance, argmax-pair value, peak mass, image confidences, ...) and fit a small
calibrator y ~ f(features) on the held battles (true results), then apply it to the test submission.

Features mirror the current best test pipeline (softmask_submit.py: committee+cnn2b pooled wc .85, T .8,
soft mask a_s .5, T_s = T). On held we run the same soft pipeline with the held-clean matrix fnh_ens_M and the
held-excluded soft pseudo beliefs (as softmask_held.py does).

Usage:
  python calib.py feats-held            # cache out/calib/held_feats.npz
  python calib.py feats-test            # cache out/calib/test_feats.npz
  python calib.py cv                    # k-fold CV of calibrators on held
  python calib.py fit                   # fit chosen calibrator on all held -> out/calib/calib.npz
  python calib.py apply ../submissions/IN.csv ../submissions/OUT.csv   # IN must be the matching soft submission
"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, numpy as np, pandas as pd
from pipeline import P, N, held, held_names, load_topk, test_pairs, known_mask, rmse
from softmask import base_mask, unl_logw, softmax_T, accum_logw, fast_pool

OUT = P('out', 'calib'); os.makedirs(OUT, exist_ok=True)
CFG = dict(cnn='cnn2b', wc=0.85, T=0.8, a_s=0.5, ks=8, k=8, au=1.0)
FEATS = ['p', 'sd', 'pmax', 'mtop', 'c1', 'c2', 'm1', 'm2', 'ent', 'lden', 'm2nd', 'p2nd']


def _chunk_feats(q1, q2, w, Ms):
    """q1,q2 (n,k); w,Ms (n,k,k) -> dict of per-row features of the pair posterior."""
    J = q1[:, :, None] * w * q2[:, None, :]
    den = J.sum((1, 2)); Pp = J / np.maximum(den, 1e-300)[:, None, None]
    mean = (Pp * Ms).sum((1, 2)); ex2 = (Pp * Ms ** 2).sum((1, 2))
    n, k, _ = Pp.shape; flat = Pp.reshape(n, -1); Mf = Ms.reshape(n, -1)
    o = np.argsort(-flat, 1)[:, :2]
    pm = np.take_along_axis(flat, o, 1); mv = np.take_along_axis(Mf, o, 1)
    ent = -(flat * np.log(np.maximum(flat, 1e-300))).sum(1)
    return dict(p=np.clip(mean, 0, 10), sd=np.sqrt(np.maximum(ex2 - mean ** 2, 0)), pmax=pm[:, 0], mtop=mv[:, 0],
                p2nd=pm[:, 1], m2nd=mv[:, 1], m1=Pp.sum(2).max(1), m2=Pp.sum(1).max(1), ent=ent,
                lden=np.log(np.maximum(den, 1e-300)))


def feats_soft(M, logw_fixed, I, L, pairs, T=0.8, alpha_s=0.5, ks=8, chunk=2000):
    """Same computation as softmask.predict_soft (T_s=None, floor=0, iters=1) but returning posterior features."""
    q = softmax_T(L, T); a, b = pairs[:, 0], pairs[:, 1]
    Wf = np.exp(logw_fixed); ia, ib = I[a, :ks], I[b, :ks]
    Pr = np.empty((len(a), ks, ks))
    for s in range(0, len(a), 20000):
        sl = slice(s, s + 20000); v = Wf[ia[sl, :, None], ib[sl, None, :]]
        p = q[a[sl], :ks, None] * q[b[sl], None, :ks] * v
        Pr[sl] = p / np.maximum(p.sum((1, 2), keepdims=True), 1e-30)
    lw_set = accum_logw(ia, ib, Pr)
    res = {f: np.zeros(len(pairs)) for f in FEATS}
    for s in range(0, len(pairs), chunk):
        sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = I[sa], I[sb]
        lw = alpha_s * lw_set[i1[:, :, None], i2[:, None, :]]
        if alpha_s: lw[:, :ks, :ks] -= alpha_s * np.log(np.clip(1 - Pr[s:s+chunk], 1e-6, 1))
        w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(lw)
        d = _chunk_feats(q[sa], q[sb], w, M[i1[:, :, None], i2[:, None, :]].astype(np.float64))
        for f in d: res[f][s:s+chunk] = d[f]
    qq = softmax_T(L, T)[:, 0]
    res['c1'] = np.minimum(qq[a], qq[b]); res['c2'] = np.maximum(qq[a], qq[b])
    return res


def feats_hard(M, mask, I, L, pairs, T=0.8, conf=0.9, chunk=2000):
    """Same as pipeline.predict_excl but returning posterior features."""
    c = np.exp(L[:, 0]); a, b = pairs[:, 0], pairs[:, 1]
    sure = (c[a] > conf) & (c[b] > conf) & (I[a, 0] < I[b, 0])
    m2 = mask.copy(); m2[I[a[sure], 0], I[b[sure], 0]] = False
    q = softmax_T(L, T); res = {f: np.zeros(len(pairs)) for f in FEATS}
    for s in range(0, len(pairs), chunk):
        sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = I[sa], I[sb]
        w = np.where(sure[s:s+chunk, None, None], mask[i1[:, :, None], i2[:, None, :]], m2[i1[:, :, None], i2[:, None, :]]).astype(np.float64)
        d = _chunk_feats(q[sa], q[sb], w, M[i1[:, :, None], i2[:, None, :]].astype(np.float64))
        for f in d: res[f][s:s+chunk] = d[f]
    res['c1'] = np.minimum(q[a, 0], q[b, 0]); res['c2'] = np.maximum(q[a, 0], q[b, 0])
    return res


def held_IL(cnn, wc):
    CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
    hn = held_names(); UI, UL = load_topk(P('probs', f'{cnn}_unl_top32.npz'))
    un = pd.read_csv(P('probs', f'{cnn}_unl_names.csv')).iloc[:, 0].values
    pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in hn])
    return fast_pool([(CI, CL), (UI[sel], UL[sel])], [wc, 1 - wc])


def held_feats(mode='soft', g=CFG):
    M = np.load(P('out', 'hyb', 'fnh_ens_M.npy')).astype(np.float64); pl, y, rows = held()
    I, L = held_IL(g['cnn'], g['wc'])
    if mode == 'hard':
        f = feats_hard(M, known_mask(P('out', 'pseudo_cc_noheld.npz'), 0.99, rows), I, L, pl, g['T'], 0.9)
    else:
        base = base_mask(); lu = unl_logw(P('out', 'softmask', 'pseudo_cc_noheld_top.npz'), base, True, k=g['k'])
        f = feats_soft(M, np.where(base, 0.0, -np.inf) + g['au'] * lu, I, L, pl, g['T'], g['a_s'], g['ks'])
    f['y'] = y; return f


def test_feats(g=CFG, matrix='matrix_ens_ps.npy'):
    M = np.load(P('models', matrix)).astype(np.float64)
    pairs, names = test_pairs()
    I, L = load_topk(P('probs', 'committee_test_top32.npz'))
    assert (pd.read_csv(P('probs', f"{g['cnn']}_test_names.csv")).iloc[:, 0].values == names).all()
    CI, CL = load_topk(P('probs', f"{g['cnn']}_test_top32.npz")); I, L = fast_pool([(I, L), (CI, CL)], [g['wc'], 1 - g['wc']])
    base = base_mask(); lu = unl_logw(P('out', 'softmask', 'pseudo_cc_top.npz'), base, False, k=g['k'])
    return feats_soft(M, np.where(base, 0.0, -np.inf) + g['au'] * lu, I, L, pairs, g['T'], g['a_s'], g['ks'])


def load_feats(name):
    z = np.load(os.path.join(OUT, name)); return {k: z[k] for k in z.files}


def design(f):
    """Shrink toward the argmax-pair value with a gate linear in the peak pair mass:
    p' = p + (w0 + w1 * pmax) * (mtop - p).  (w0 < 0: pushes AWAY from mtop when the posterior is diffuse.)"""
    d = f['mtop'] - f['p']; return np.c_[d, d * f['pmax']]

def fit_w(f, idx=None):
    F, r = design(f), f['y'] - f['p']
    if idx is not None: F, r = F[idx], r[idx]
    return np.linalg.lstsq(F, r, rcond=None)[0]

def apply_w(f, w, scale=1.0): return np.clip(f['p'] + scale * design(f) @ w, 0, 10)

def cv(f, reps=10, k=5):
    y, n = f['y'], len(f['y']); out = []
    for rep in range(reps):
        perm = np.random.default_rng(rep).permutation(n); pr = np.zeros(n)
        for te in np.array_split(perm, k):
            pr[te] = apply_w({kk: v[te] for kk, v in f.items()}, fit_w(f, np.setdiff1d(perm, te)))
        out.append(rmse(pr, y))
    return float(np.mean(out)), float(np.std(out))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'feats-held':
        for mode in sys.argv[2:] or ['soft', 'hard']:
            f = held_feats(mode); np.savez(os.path.join(OUT, f'held_feats_{mode}.npz'), **f)
            print(mode, 'held RMSE', rmse(f['p'], f['y']), flush=True)
    elif cmd == 'feats-test':
        f = test_feats(); np.savez(os.path.join(OUT, 'test_feats.npz'), **f); print('test mean', f['p'].mean(), f['p'].std())
    elif cmd == 'cv':
        for mode in ['soft', 'hard']:
            pth = os.path.join(OUT, f'held_feats_{mode}.npz')
            if not os.path.exists(pth): np.savez(pth, **held_feats(mode))
            f = load_feats(f'held_feats_{mode}.npz'); m, s = cv(f)
            print(f'{mode}: held RMSE {rmse(f["p"], f["y"]):.4f} -> 5-fold x10 CV {m:.4f} +- {s:.4f}')
    elif cmd == 'fit':
        pth = os.path.join(OUT, 'held_feats_soft.npz')
        if not os.path.exists(pth): np.savez(pth, **held_feats('soft'))
        f = load_feats('held_feats_soft.npz'); w = fit_w(f)
        np.savez(os.path.join(OUT, 'calib.npz'), w=w, cfg=str(CFG))
        print('w', w, 'in-sample', rmse(apply_w(f, w), f['y']), 'raw', rmse(f['p'], f['y']), 'CV', cv(f))
    elif cmd == 'apply':
        # python calib.py apply OUT.csv [scale]   (recomputes the test features of the softmask_submit.py best pipeline)
        out = sys.argv[2]; scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
        pth = os.path.join(OUT, 'test_feats.npz')
        if not os.path.exists(pth): np.savez(pth, **test_feats())
        f = load_feats('test_feats.npz'); w = np.load(os.path.join(OUT, 'calib.npz'))['w']
        p = apply_w(f, w, scale)
        ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p; ss.to_csv(out, index=False)
        print(out, 'w', w, 'scale', scale, 'mean', p.mean(), 'rms change vs uncalibrated', float(np.sqrt(np.mean((p - f['p']) ** 2))))
