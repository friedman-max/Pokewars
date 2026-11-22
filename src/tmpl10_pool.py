"""tmpl10: sanity checks of the tgap2 loglin pool (weights/deltas) on held.
  python tmpl10_pool.py --tags cnn1,cnn2a,cnn3a,knn2b,tmpl9 --variants std,nonneg,...  --Ts 0.9,1.0,1.1
--save writes the last variant's params to the tgap2 params file (out/tgap/pool_committee_<tags>.npz), e.g. --tags tmpl9 --variants std --save
Variants (name:spec, comma separated list of specs):
  std            tgap2 fit (pool2.fit_stack loglin, l2 1e-3)
  fixd           deltas fixed at 0.69 (no delta fit), weights free
  nonneg         w >= 0 (w = softplus), deltas free
  sub=a+b        only sources a,b (committee is 'committee'); others get w 0
  xfit0/xfit1    fit on images of even/odd held battles only (cross-fit check: evaluate the other half)
  load           the saved tgap2 params
Held eval replicates tgap2 held (auto p1-map, hpseudo v3_noheld_top, a_s 1, test battles as extra rows)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import argparse, numpy as np, torch
from pipeline import P, held, rmse, test_pairs
from pool2 import load_sources, union, label_col, pseudo_truth, combine, fmt
from tgap_lib import predict_soft_x
from tgap2 import mapped_test, load_params

torch.set_num_threads(1)


def fit(F, miss, dup, y, ok, use, nonneg=False, fixd=None, l2=1e-3):
    S = F.shape[2]; use = torch.tensor(use, dtype=torch.float32)
    Ft = torch.tensor(F[ok]); Mt = torch.tensor(miss[ok], dtype=torch.float32); Dt = torch.tensor(dup[ok]); yt = torch.tensor(y[ok])
    u = torch.tensor([1.0] + [0.2] * (S - 1), requires_grad=True)
    d = torch.full((S,), 0.0, requires_grad=fixd is None)
    ps = [u] + ([d] if fixd is None else [])
    opt = torch.optim.LBFGS(ps, max_iter=300, line_search_fn='strong_wolfe')
    def W(): return (torch.nn.functional.softplus(4 * u) / 4 if nonneg else u) * use
    def D(): return torch.nn.functional.softplus(d) if fixd is None else torch.full((S,), fixd)
    def loss():
        opt.zero_grad(); sc = ((Ft - Mt * D()) @ W()).masked_fill(Dt, -1e9)
        L = -torch.log_softmax(sc, 1).gather(1, yt[:, None]).mean(); L.backward(); return L
    opt.step(loss)
    with torch.no_grad():
        sc = ((Ft - Mt * D()) @ W()).masked_fill(Dt, -1e9); fl = float(-torch.log_softmax(sc, 1).gather(1, yt[:, None]).mean())
        return {'w': W().numpy().astype(np.float64), 'delta': D().numpy().astype(np.float64)}, fl


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--tags', required=True); ap.add_argument('--variants', default='load,std')
    ap.add_argument('--Ts', default='0.9,1.0,1.1'); ap.add_argument('--a_s', type=float, default=1.0); ap.add_argument('--save', action='store_true', help='save the (last) variant params as the tgap2 params file of --tags')
    g = ap.parse_args(); tags = g.tags.split(','); names = ['committee'] + tags
    hs, hn = load_sources(tags, 'held'); ts, _ = load_sources(tags, 'test')
    cand, F, miss, dup = union(hs); lab, ok = pseudo_truth(hn); y = label_col(cand, dup, lab); ok = ok & (y >= 0)
    pl, yb, _ = held(); h0, h1 = slice(0, None, 2), slice(1, None, 2)
    img0 = np.zeros(len(hn), bool); img0[pl[h0].ravel()] = True; img1 = np.zeros(len(hn), bool); img1[pl[h1].ravel()] = True
    print(f'fit images {ok.sum()} / {len(ok)}; even-battle imgs {img0.sum()} odd {img1.sum()} both {(img0 & img1).sum()}', flush=True)
    M = np.load(P('out', 'mat2', 'fin_nh_ens_M.npy')).astype(np.float64)
    from softmask import base_mask, unl_logw
    base = base_mask(); lu = np.where(base, 0.0, -np.inf) + unl_logw(P('out', 'pseudo3', 'v3_noheld_top.npz'), base, True, k=8)
    tp, _ = test_pairs()
    for spec in g.variants.split(','):
        use = np.ones(len(names)); sel = ok; kw = {}
        if spec == 'load': prm = load_params(tags); fl = float('nan')
        else:
            for part in spec.split('/'):
                if part == 'nonneg': kw['nonneg'] = True
                elif part == 'fixd': kw['fixd'] = 0.69
                elif part.startswith('sub='): use = np.array([float(n in part[4:].split('+')) for n in names])
                elif part == 'xfit0': sel = ok & img0 & ~img1
                elif part == 'xfit1': sel = ok & img1 & ~img0
            prm, fl = fit(F, miss, dup, y, sel, use, **kw)
        tsm, _ = mapped_test(tags, hs, ts, 'auto', 0.03)
        Ih, Lh = combine(hs, 'loglin', prm); It, Lt = combine(tsm, 'loglin', prm)
        res = []
        for T in [float(t) for t in g.Ts.split(',')]:
            p = predict_soft_x(M, lu, Ih, Lh, pl, T, g.a_s, 8, extra=(It, Lt, tp))
            res.append(f'T{T}: {rmse(p, yb):.4f} ({rmse(p[h0], yb[h0]):.4f}/{rmse(p[h1], yb[h1]):.4f})')
        if g.save:
            from tgap2 import params_path
            np.savez(params_path(tags), tags=np.array(tags), model='loglin', **prm); print('saved', params_path(tags))
        acc = np.mean(Ih[ok, 0] == lab[ok])
        print(f'{spec:28s} fitnll {fl:.4f} pacc {acc:.4f} {fmt(prm)}\n    ' + '  '.join(res), flush=True)
