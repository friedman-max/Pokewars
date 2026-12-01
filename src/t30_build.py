"""t30 build: tmpl30 = tmpl29 + unlabeled-train battles whose pseudo pair is inconsistent with their own result
(|result - labeled-only matrix out/t30/lab_h5_M.npy at the top pair| > --thr) removed from the unl exclusion term.
Held check (noheld beliefs v3_noheld_top, nh_h10) and test build (v3_top, all unl rows, all_h10). --thr inf reproduces tmpl29.
Usage (src/): python -I t30_build.py --ptag tmpl29p --tag tmpl30 --thr 0.5"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '4')
import sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P
import t29_comb as C
from softmask import base_mask, unl_rows, pair_post, accum_logw


def unl_flagged(pz, drop_held, thr, base, k=8):
    z = np.load(pz, allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}; u = unl_rows(drop_held)
    a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2])
    I = z['idx'][:, :k].astype(np.int64); q = z['prob'][:, :k].astype(np.float64); ia, ib = I[a], I[b]
    Pr = pair_post(ia, q[a], ib, q[b], base); ML = np.load(P('out', 't30', 'lab_h5_M.npy')).astype(np.float64)
    keep = np.abs(u.result.values - ML[ia[:, 0], ib[:, 0]]) <= thr
    print(f'{os.path.basename(pz)}: {len(u)} battles, removed {(~keep).sum()} (|res| > {thr})', flush=True)
    return accum_logw(ia[keep], ib[keep], Pr[keep])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--ptag', default='tmpl29p'); ap.add_argument('--tag', default='tmpl30')
    ap.add_argument('--thr', type=float, default=0.5); ap.add_argument('--ufloor', type=float, default=4.0)
    ap.add_argument('--M', default=P('out', 't25', 'all_h10_M.npy')); ap.add_argument('--Mh', default=P('out', 't25', 'nh_h10_M.npy'))
    g = ap.parse_args(); base = base_mask()
    env = C.held_env(g.ptag, g.Mh); y = env.y; env.unl = unl_flagged(P('out', 'pseudo3', 'v3_noheld_top.npz'), True, g.thr, base)
    env.ufloor = g.ufloor; e = (env.pred(env.excl(0.8, 0.8, 1.0, 8, 1.0)) - y) ** 2
    e29 = (np.load(P('out', 't30', 'p29_held.npy')) - y) ** 2
    print(f'held {C.hs(e)} vs tmpl29 {C.dss(e, e29)}', flush=True)
    env = C.test_env(g.ptag, g.M); env.unl = unl_flagged(P('out', 'pseudo3', 'v3_top.npz'), False, g.thr, base); env.ufloor = g.ufloor
    p = env.pred(env.excl(0.8, None, 1.0, 8, 1.0))
    r29 = pd.read_csv(P('submissions', 'tgap_tmpl29.csv')); ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p
    assert (ss.iloc[:, 0].values == r29.iloc[:, 0].values).all() and len(ss) == len(r29) == 80000
    out = P('submissions', f'tgap_{g.tag}.csv'); ss.to_csv(out, index=False); dd = p - r29.result.values
    print(out, 'rows %d mean %.4f; rms diff vs tmpl29 %.5f max %.3f, rows changed > 0.01: %d' % (len(p), p.mean(), np.sqrt((dd ** 2).mean()), np.abs(dd).max(), (np.abs(dd) > 0.01).sum()))
