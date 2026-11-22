"""Generic held->test transfer pipeline over any set of CNN tags (committee always included).
Transfer rule (tgap_held.py findings): for every source whose held and test top-1 confidence profiles differ
(KS statistic on top-1 prob > --ks_thr), quantile-map its TEST top-1 prob onto its HELD distribution (p1_map,
per-image temperature, ranks kept) before pooling; pool with loglin weights fit on held pseudo labels; tune T, a_s on
held with the 80k test battles (mapped, pooled) as extra in-set exclusion rows; use those values on test.

  python tgap2.py profile --tags cnn1,cnn2a,cnn2b,cnn3a
  python tgap2.py fit     --tags ...                 -> out/tgap/pool_<tags>.npz (pool2.fit_stack loglin, l2 1e-3)
  python tgap2.py held    --tags ... [--as 0.5,1,1.5 --Ts 0.9,1,1.1,1.2] [--map auto|all|none|committee,cnn3a]
  python tgap2.py submit  --tags ... --T 1.05 --a_s 1.0 --out ../submissions/X.csv [--matrix matrix_ens_ps2.npy]
Held eval uses the held-clean matrix out/mat2/fin_nh_ens_M.npy and lu from out/mat2/pool2_held_cache.npz."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import argparse, numpy as np, pandas as pd
from pipeline import P, held, rmse, test_pairs
from pool2 import load_sources, union, label_col, pseudo_truth, fit_stack, combine, fmt
from tgap_lib import p1_map, predict_soft_x, lognorm

BINS = [0, 0.5, 0.8, 0.9, 0.95, 0.99, 0.999, 1.01]


def p1(L): return np.exp(lognorm(L)[:, 0])


def ks_stat(a, b):
    x = np.sort(np.r_[a, b]); return float(np.abs(np.searchsorted(np.sort(a), x, 'right') / len(a)
                                                 - np.searchsorted(np.sort(b), x, 'right') / len(b)).max())


def agree_tab(L, I, ref_top):
    pp = p1(L); d = np.digitize(pp, BINS); ag = I[:, 0] == ref_top
    return ' '.join(f'{ag[d == k].mean():.3f}({(d == k).mean():.3f})' for k in range(1, len(BINS)))


def params_path(tags): return P('out', 'tgap', 'pool_' + '_'.join(['committee'] + tags) + '.npz')


def load_params(tags, path=None):
    z = np.load(path or params_path(tags), allow_pickle=True)
    assert list(z['tags']) == tags, (list(z['tags']), tags)
    return {k: z[k] for k in z.files if k not in ('tags', 'model')}


def mapped_test(tags, hs, ts, which, ks_thr):
    """Return test sources with the chosen sources p1-mapped onto their held profile, and the list mapped."""
    names = ['committee'] + tags; out = []; done = []
    for nm, (Ih, Lh), (It, Lt) in zip(names, hs, ts):
        k = ks_stat(p1(Lh), p1(Lt))
        do = which == 'all' or (which == 'auto' and k > ks_thr) or (which not in ('auto', 'all', 'none') and nm in which.split(','))
        if do: Lt = p1_map(Lt, Lh)[0]; done.append(f'{nm}(KS {k:.3f})')
        out.append((It, Lt))
    return out, done


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['profile', 'fit', 'held', 'submit'])
    ap.add_argument('--tags', required=True); ap.add_argument('--params', default=None)
    ap.add_argument('--map', default='auto'); ap.add_argument('--ks_thr', type=float, default=0.03)
    ap.add_argument('--as', dest='as_', default='0.5,1.0,1.5'); ap.add_argument('--Ts', default='0.9,1.0,1.1,1.2')
    ap.add_argument('--T', type=float, default=1.05); ap.add_argument('--a_s', type=float, default=1.0)
    ap.add_argument('--out', default=None); ap.add_argument('--matrix', default='matrix_ens_ps2.npy'); ap.add_argument('--pseudo', default=P('out', 'softmask', 'pseudo_cc_top.npz'))
    ap.add_argument('--tie', default=None, help='t14 tie file (out/t14/tie_<tag>.npz): split identical-silhouette pairs 50/50 in the pooled posterior')
    ap.add_argument('--hpseudo', default=None, help='held mode: held-clean pseudo file for the unlabeled soft mask (default: lu cached in out/mat2/pool2_held_cache.npz = softmask/pseudo_cc_noheld_top)')
    g = ap.parse_args(); tags = [t for t in g.tags.split(',') if t]
    hs, hn = load_sources(tags, 'held')

    if g.mode == 'fit':
        cand, F, miss, dup = union(hs); lab, ok = pseudo_truth(hn)
        prm = fit_stack(F, miss, dup, label_col(cand, dup, lab), ok, 'loglin', l2=1e-3)
        os.makedirs(P('out', 'tgap'), exist_ok=True); np.savez(params_path(tags), tags=np.array(tags), model='loglin', **prm)
        print(params_path(tags), fmt(prm)); raise SystemExit

    ts, _ = load_sources(tags, 'test')
    if g.mode == 'profile':
        ref = 'cnn2b' if 'cnn2b' in tags else tags[0]; r = tags.index(ref) + 1
        alt = 'cnn2a' if 'cnn2a' in tags else tags[0]; ra = tags.index(alt) + 1
        print('p1 quantiles 1/5/10/25/50%; agreement with', ref, '(', alt, 'for', ref, ') by p1 bin', BINS[1:], '(bin mass)')
        for nm, (Ih, Lh), (It, Lt) in zip(['committee'] + tags, hs, ts):
            rr = ra if nm == ref else r
            ph, pt = p1(Lh), p1(Lt)
            print(f'{nm:9s} KS {ks_stat(ph, pt):.3f}  held q {np.round(np.percentile(ph, [1, 5, 10, 25, 50]), 3)}  test q {np.round(np.percentile(pt, [1, 5, 10, 25, 50]), 3)}'
                  f'  top1 agree held {np.mean(Ih[:, 0] == hs[rr][0][:, 0]):.4f} test {np.mean(It[:, 0] == ts[rr][0][:, 0]):.4f}')
            print('   held  ', agree_tab(Lh, Ih, hs[rr][0][:, 0]))
            print('   test  ', agree_tab(Lt, It, ts[rr][0][:, 0]))
            Ltm = p1_map(Lt, Lh)[0]
            print('   test->held mapped', agree_tab(Ltm, It, ts[rr][0][:, 0]))
        ci = 0
        for nm, (Ih, _), (It, _) in zip(['committee'] + tags, hs, ts):
            print(f'{nm:9s} top1 agree with committee: held {np.mean(Ih[:, 0] == hs[ci][0][:, 0]):.4f} test {np.mean(It[:, 0] == ts[ci][0][:, 0]):.4f}')
        raise SystemExit

    prm = load_params(tags, g.params); print('params', fmt(prm), flush=True)
    tsm, done = mapped_test(tags, hs, ts, g.map, g.ks_thr); print('p1-mapped test sources:', done, flush=True)
    It, Lt = combine(tsm, 'loglin', prm); tp, names = test_pairs()
    if g.tie:
        from t14_score import tie_eq
        TZ = np.load(g.tie); It, Lt, nt = tie_eq(It, Lt, TZ['test'], float(TZ['ra'])); print('tie: test rows', nt, flush=True)
    if g.mode == 'held':
        pl, y, _ = held(); M = np.load(P('out', 'mat2', os.environ.get('HM', 'fin_nh_ens_M.npy'))).astype(np.float64)
        if g.hpseudo:
            from softmask import base_mask, unl_logw
            base = base_mask(); lu = np.where(base, 0.0, -np.inf) + unl_logw(g.hpseudo, base, True, k=8); print('held lu from', g.hpseudo, flush=True)
        else: lu = np.load(P('out', 'mat2', 'pool2_held_cache.npz'))['lu']
        Ih, Lh = combine(hs, 'loglin', prm)
        if g.tie: Ih, Lh, nh = tie_eq(Ih, Lh, TZ['held'], float(TZ['ra'])); print('tie: held rows', nh, flush=True)
        h0, h1 = slice(0, None, 2), slice(1, None, 2)
        for a_s in [float(a) for a in g.as_.split(',')]:
            res = []
            for T in [float(t) for t in g.Ts.split(',')]:
                p = predict_soft_x(M, lu, Ih, Lh, pl, T, a_s, 8, extra=(It, Lt, tp))
                res.append(f'T{T}: {rmse(p, y):.4f} ({rmse(p[h0], y[h0]):.4f}/{rmse(p[h1], y[h1]):.4f})')
            print(f'a_s {a_s:<4}', '  '.join(res), flush=True)
    else:
        from softmask import base_mask, unl_logw, predict_soft
        M = np.load(P('models', g.matrix)).astype(np.float64)
        base = base_mask(); lu = unl_logw(g.pseudo, base, False, k=8)
        p = predict_soft(M, np.where(base, 0.0, -np.inf) + lu, It, Lt, tp, g.T, alpha_s=g.a_s, ks=8, T_s=0.0)
        ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p; ss.to_csv(g.out, index=False)
        print(g.out, 'mean %.4f std %.4f' % (p.mean(), p.std()))
        ref = P('submissions', 'tgap_p1_T105_as1_m2.csv')
        q = pd.read_csv(ref).result.values
        print('vs tgap_p1_T105_as1_m2 (public 81.80): rms diff %.4f' % np.sqrt(np.mean((p - q) ** 2)))
