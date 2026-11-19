"""Run the template likelihood (tmpl_score) on the uncertain images of a split.
  python tmpl_run.py held --thr 0.99 --K 8 --R 4      -> out/tmpl/held_ll_<chunk>.npz
  python tmpl_run.py test --thr 0.99 --K 8 --R 4      -> out/tmpl/test_ll_<chunk>.npz
Images with pooled top-1 < thr are processed in ascending-confidence order, in chunks (resumable)."""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
from tmpl_score import coarse, refine, prep

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--K', type=int, default=8); ap.add_argument('--R', type=int, default=4)
    ap.add_argument('--steps', type=int, default=60); ap.add_argument('--prior', type=float, default=0.3); ap.add_argument('--chunk', type=int, default=2000)
    ap.add_argument('--max', type=int, default=0)
    g = ap.parse_args(); d = pooled(); cv, M = class_variants()
    I, L, names = (d['Ih'], d['Lh'], d['hn']) if g.split == 'held' else (d['It'], d['Lt'], d['tn'])
    p1 = np.exp(L[:, 0]); sel = np.where(p1 < g.thr)[0]; sel = sel[np.argsort(p1[sel])]
    if g.max: sel = sel[:g.max]
    print(g.split, 'uncertain images', len(sel), flush=True)
    for ci, s0 in enumerate(range(0, len(sel), g.chunk)):
        f = os.path.join(OUT, f'{g.split}_ll_{ci:03d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); ix = sel[s0:s0 + g.chunk]; C = I[ix, :g.K]
        X = images(names[ix], 'train' if g.split == 'held' else 'test'); Xi, _ = prep(X)
        pairs = np.array([(k, c) for k in range(len(ix)) for c in C[k]])
        rho, S = coarse(Xi, pairs, cv, M, R=g.R)
        t1 = time.time()
        ll = refine(X, pairs[:, 0].repeat(g.R), S.reshape(-1, 6), M, steps=g.steps, prior=g.prior, chunk=4096, log=False)
        np.savez(f, ix=ix, C=C, rho=rho.reshape(len(ix), g.K), ll=ll.reshape(len(ix), g.K, g.R), S=S.reshape(len(ix), g.K, g.R, 6))
        print(f'chunk {ci} n={len(ix)} coarse {t1 - t0:.0f}s refine {time.time() - t1:.0f}s', flush=True)
