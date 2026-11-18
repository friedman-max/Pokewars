"""Generic combination of several top-32 posterior sources (committee + any CNN tags).

Sources are aligned on a common image list ('held' images of pipeline.held(), or the sorted test images).
Every model works on the union of the sources' top-32 candidates per image:
  F[n, c, s] = log p_s(c) of source s (classes outside s's top-32 get s's min logp + delta_s), and
returns normalised log-probs over that union, of which the top-32 are kept (same format as probs/*.npz).

Models (params dict):
  'loglin'  : score = sum_s w_s F_s                                (w_s act as per-source inverse temperatures)
  'linear'  : p = sum_s pi_s softmax(F_s / tau_s)                  (mixture pooling)
  'stack'   : score = sum_s w_s(x) F_s + bonus, with w_s(x) = a_s + b_s * p1_s(x) + c_s * agree_s(x)
              (p1_s = top-1 prob of source s, agree_s = source s top-1 equals the log-linear consensus top-1),
              fit by NLL on pseudo labels with torch.
Library + CLI for held experiments: python pool2.py [--tags cnn2a cnn2b ...]
"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import numpy as np, pandas as pd
from pipeline import P, load_topk, held, held_names, test_pairs, known_mask, predict_excl, rmse

# ---------------------------------------------------------------- loading
def load_sources(tags, split='held'):
    """[(I, L)] for committee + tags, aligned to held images (split='held') or test images (split='test')."""
    if split == 'held':
        names = held_names(); out = [load_topk(P('probs', 'committee_held_top32.npz'))]
        for t in tags:
            UI, UL = load_topk(P('probs', f'{t}_unl_top32.npz'))
            un = pd.read_csv(P('probs', f'{t}_unl_names.csv')).iloc[:, 0].values
            pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in names])
            out.append((UI[sel], UL[sel]))
    else:
        _, names = test_pairs(); out = [load_topk(P('probs', 'committee_test_top32.npz'))]
        for t in tags:
            nf = P('probs', f'{t}_test_names.csv')
            if os.path.exists(nf): assert (pd.read_csv(nf).iloc[:, 0].values == names).all(), t
            out.append(load_topk(P('probs', f'{t}_test_top32.npz')))
            if not os.path.exists(nf):   # e.g. cnn1: no names file, rows assumed in sorted test-name order
                agree = (out[-1][0][:, 0] == out[0][0][:, 0]).mean()
                assert agree > 0.85, f'{t}: top-1 agreement with committee {agree:.3f}; test row order looks wrong'
    return out, names

def union(sources, sl=slice(None)):
    """cand (n,K) int64, F (n,K,S) float32 (missing -> source min logp), miss (n,K,S) bool, dup (n,K) bool."""
    cand = np.concatenate([I[sl] for I, _ in sources], 1).astype(np.int64)
    cand.sort(1); dup = np.zeros(cand.shape, bool); dup[:, 1:] = cand[:, 1:] == cand[:, :-1]
    n, K = cand.shape; S = len(sources)
    F = np.empty((n, K, S), np.float32); miss = np.empty((n, K, S), bool)
    for s, (I, L) in enumerate(sources):
        Is, Ls = I[sl].astype(np.int64), L[sl].astype(np.float32)
        o = np.argsort(Is, 1); Is = np.take_along_axis(Is, o, 1); Ls = np.take_along_axis(Ls, o, 1)
        j = np.minimum(np.array([np.searchsorted(Is[r], cand[r]) for r in range(n)]), Is.shape[1] - 1)
        hit = np.take_along_axis(Is, j, 1) == cand
        F[:, :, s] = np.where(hit, np.take_along_axis(Ls, j, 1), Ls.min(1, keepdims=True)); miss[:, :, s] = ~hit
    return cand, F, miss, dup

def feats(F, miss):
    """Per-image, per-source features: top-1 prob p1 (n,S) and agreement of source top-1 with the sum-consensus."""
    Fm = np.where(miss, -np.inf, F)
    p1 = np.exp(Fm.max(1)); top = Fm.argmax(1)                              # (n,S)
    cons = F.sum(2).argmax(1)                                              # (n,)
    agree = (top == cons[:, None]).astype(np.float32)
    return p1.astype(np.float32), agree

# ---------------------------------------------------------------- models
def scores(model, prm, F, miss, dup):
    """Normalised log-probs over the union (n,K); dup columns -> -inf."""
    S = F.shape[2]
    delta = np.asarray(prm.get('delta', np.zeros(S)), np.float32)
    Fd = F - miss * delta                                                   # extra penalty for missing classes
    if model == 'loglin':
        sc = Fd @ np.asarray(prm['w'], np.float32)
    elif model == 'linear':
        tau = np.asarray(prm['tau'], np.float32); pi = np.asarray(prm['pi'], np.float64); pi = pi / pi.sum()
        Z = Fd / tau; Z = np.where(dup[:, :, None], -np.inf, Z)
        Z = Z - Z.max(1, keepdims=True); E = np.exp(Z); E /= E.sum(1, keepdims=True)
        sc = np.log(np.maximum(E @ pi, 1e-300)).astype(np.float32)
    elif model == 'stack':
        p1, ag = feats(F, miss)
        w = np.asarray(prm['a'])[None] + np.asarray(prm['b'])[None] * p1 + np.asarray(prm['c'])[None] * ag
        sc = np.einsum('nks,ns->nk', Fd, w.astype(np.float32))
    else:
        raise ValueError(model)
    sc = np.where(dup, -np.inf, sc)
    m = sc.max(1, keepdims=True); return sc - (m + np.log(np.exp(sc - m).sum(1, keepdims=True)))

def combine(sources, model, prm, k=32, chunk=20000):
    """Pooled top-k (I, L) with L normalised log-probs (over the candidate union)."""
    n = sources[0][0].shape[0]; I = np.zeros((n, k), np.int64); L = np.zeros((n, k), np.float32)
    for s0 in range(0, n, chunk):
        sl = slice(s0, min(n, s0 + chunk)); cand, F, miss, dup = union(sources, sl)
        sc = scores(model, prm, F, miss, dup); o = np.argsort(-sc, 1)[:, :k]
        I[sl] = np.take_along_axis(cand, o, 1); L[sl] = np.take_along_axis(sc, o, 1)
    return I, L

def fit_stack(F, miss, dup, y_col, ok, model='stack', l2=1e-3, init=None, steps=300, fit_delta=True):
    """Fit params by NLL of the pseudo label (column y_col in the union) on images `ok`. Returns params dict."""
    import torch
    torch.set_num_threads(1)
    S = F.shape[2]
    Ft = torch.tensor(F[ok]); Mt = torch.tensor(miss[ok], dtype=torch.float32); Dt = torch.tensor(dup[ok])
    yt = torch.tensor(y_col[ok])
    p1, ag = feats(F[ok], miss[ok]); p1 = torch.tensor(p1); ag = torch.tensor(ag)
    th = {}
    if model == 'loglin':
        th['w'] = torch.tensor(init['w'] if init else [1.0] + [0.2] * (S - 1), dtype=torch.float32, requires_grad=True)
    elif model == 'linear':
        th['ltau'] = torch.zeros(S, requires_grad=True); th['lpi'] = torch.zeros(S, requires_grad=True)
    else:
        th['a'] = torch.tensor([1.0] + [0.2] * (S - 1), requires_grad=True)
        th['b'] = torch.zeros(S, requires_grad=True); th['c'] = torch.zeros(S, requires_grad=True)
    th['delta'] = torch.full((S,), 0.0 if fit_delta else -30.0, requires_grad=fit_delta)
    opt = torch.optim.LBFGS([v for v in th.values() if v.requires_grad], max_iter=steps, line_search_fn='strong_wolfe')
    def loss_fn():
        opt.zero_grad()
        Fd = Ft - Mt * torch.nn.functional.softplus(th['delta'])
        if model == 'loglin':
            sc = Fd @ th['w']
        elif model == 'linear':
            Z = (Fd / torch.exp(th['ltau'])).masked_fill(Dt[:, :, None], -1e9)
            lq = torch.log_softmax(Z, 1); sc = torch.logsumexp(lq + torch.log_softmax(th['lpi'], 0), 2)
        else:
            w = th['a'][None] + th['b'][None] * p1 + th['c'][None] * ag
            sc = torch.einsum('nks,ns->nk', Fd, w)
        sc = sc.masked_fill(Dt, -1e9)
        nll = -torch.log_softmax(sc, 1).gather(1, yt[:, None]).mean()
        reg = l2 * sum((v ** 2).sum() for kk, v in th.items() if kk in ('b', 'c'))
        L = nll + reg; L.backward(); return L
    opt.step(loss_fn)
    out = {kk: v.detach().numpy().astype(np.float64) for kk, v in th.items()}
    out['delta'] = np.log1p(np.exp(out['delta']))
    if model == 'linear': out = {'tau': np.exp(out['ltau']), 'pi': np.exp(out['lpi']) / np.exp(out['lpi']).sum(), 'delta': out['delta']}
    return out

def label_col(cand, dup, lab):
    """Column of `lab` in each union row (-1 if absent)."""
    hit = (cand == lab[:, None]) & ~dup
    return np.where(hit.any(1), hit.argmax(1), -1)

def pseudo_truth(names, conf=0.99):
    z = np.load(P('out', 'pseudo_cc.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
    s = np.array([pos[n] for n in names]); return z['label'][s], z['conf'][s] > conf

def img_metrics(I, L, lab, ok):
    hit = I[ok] == lab[ok, None]; lp = np.where(hit.any(1), (hit * L[ok]).sum(1), np.log(1e-6))
    return float((I[ok, 0] == lab[ok]).mean()), float(-lp.mean())

def fmt(p):
    return ' '.join(f'{k}=' + ','.join(f'{x:.3g}' for x in np.atleast_1d(v)) for k, v in p.items())
