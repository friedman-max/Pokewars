"""t13: class-count bias correction for look-alike classes (soft, multinomial-consistent "Sinkhorn").

The recognizer has systematic within-group biases on near-identical silhouettes (test top-1 counts voltorb 231 vs
electrode 129, finizen 165 vs palafin-zero 107, ...; expected 156 +- 12.5 each since test classes are multinomial).
Fit a per-class log-bias b on the TEST posteriors only (no labels, no battle results):
    J(b) = sum_c (n_c(b) - nbar)^2 / (2 kappa nbar) + sum_c b_c^2 / (2 s^2),   n_c(b) = sum_x softmax(L_x + b[I_x])_c
Classes whose expected count cannot move (confidently recognized) keep b ~ 0; ambiguous groups get re-balanced.
The same b is applied to held and test posteriors; held is an honest check (b never sees held images).
  python t13_bias.py fit  --tags tmpl12 --s 1.0 [--kappa 1] [--T 1.0] -> out/t13/bias_<tags>_s<s>.npy
  python t13_bias.py held --tags tmpl12 --bias F [--Ts 1.0]
"""
import os, sys
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np
from pipeline import P, N
from t13_erran import OUT, load, run, hs
from tgap_lib import lognorm


def fit_bias(I, L, s=1.0, kappa=1.0, T=1.0, nbar=None, iters=200, threads=2):
    import torch
    torch.set_num_threads(threads)
    It = torch.tensor(I.astype(np.int64)); Lt = torch.tensor(lognorm(L / T))
    nbar = len(I) / N if nbar is None else nbar
    b = torch.zeros(N, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([b], max_iter=iters, line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)

    def counts():
        q = torch.softmax(Lt + b[It], 1); return torch.zeros(N, dtype=torch.float64).index_add_(0, It.reshape(-1), q.reshape(-1))

    def loss():
        opt.zero_grad(); n = counts()
        J = ((n - nbar) ** 2).sum() / (2 * kappa * nbar) + (b ** 2).sum() / (2 * s ** 2); J.backward(); return J
    with torch.no_grad(): n0 = counts().numpy()
    opt.step(loss)
    with torch.no_grad(): n1 = counts().numpy()
    return b.detach().numpy(), n0, n1


def apply(I, L, b):
    L2 = lognorm(L + b[I]); o = np.argsort(-L2, 1)
    return np.take_along_axis(I, o, 1), np.take_along_axis(L2, o, 1).astype(np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--tags', default='tmpl12')
    ap.add_argument('--s', default='1.0'); ap.add_argument('--kappa', type=float, default=1.0); ap.add_argument('--T', type=float, default=1.0)
    ap.add_argument('--bias', default=None); ap.add_argument('--Ts', default='1.0'); ap.add_argument('--names', type=int, default=1)
    g = ap.parse_args(); tags = g.tags.split(','); d = load(tags)
    if g.names:
        import pandas as pd
        c2d = np.load(P('data', 'class_to_dex.npy')); dex = c2d if c2d.min() >= 1 else c2d + 1
        idn = pd.read_csv(P('data', 'pokeapi', 'pokemon.csv')).set_index('id').identifier; nm = np.array([idn[x] for x in dex])
    y = d['y']; p0 = run(d); print('baseline held', hs(p0, y), flush=True)
    for s in [float(x) for x in g.s.split(',')]:
        if g.mode == 'fit':
            b, n0, n1 = fit_bias(d['It'], d['Lt'], s, g.kappa, g.T)
            f = os.path.join(OUT, f'bias_{"_".join(tags)}_s{s}_k{g.kappa}.npy'); np.save(f, b)
            o = np.argsort(-np.abs(b))[:12]
            print(f's {s} kappa {g.kappa}: count std {n0.std():.2f} -> {n1.std():.2f}; |b|>0.3: {(np.abs(b) > 0.3).sum()}; top:',
                  ', '.join(f'{nm[c]} {b[c]:+.2f} ({n0[c]:.0f}->{n1[c]:.0f})' for c in o), flush=True)
        else: b = np.load(g.bias)
        Ih, Lh = apply(d['Ih'], d['Lh'], b); It, Lt = apply(d['It'], d['Lt'], b)
        dd = dict(d); dd['It'], dd['Lt'] = It, Lt
        for T in [float(t) for t in g.Ts.split(',')]:
            p = run(dd, Ih, Lh, T=T); dl = (p - y) ** 2 - (p0 - y) ** 2; od = np.argsort(dl)
            print(f'   held T{T}: {hs(p, y)}  dSSE {dl.sum():+.1f} (best5 {dl[od[:5]].round(1)}, worst5 {dl[od[-5:]].round(1)}); '
                  f'top1 changed held {(Ih[:, 0] != d["Ih"][:, 0]).sum()} (correct {((Ih[:, 0] == d["tl"]) & (d["Ih"][:, 0] != d["tl"])).sum()} / '
                  f'broken {((Ih[:, 0] != d["tl"]) & (d["Ih"][:, 0] == d["tl"])).sum()})', flush=True)
