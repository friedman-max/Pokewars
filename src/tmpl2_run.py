"""Run the tmpl2 template likelihood on uncertain images (pooled top-1 < thr, ascending confidence), resumable chunks.
  NT=2 python tmpl2_run.py held --thr 0.99 --K 16 --R 8 --part 0 --nparts 2   -> out/tmpl2/<split>_ll_<chunk>.npz
Chunks are fixed by (chunk size, ascending-confidence order), so a larger thr only appends chunks."""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
from tmpl2_score import coarse, refine, prep
OUT2 = P('out', 'tmpl2'); os.makedirs(OUT2, exist_ok=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--K', type=int, default=16); ap.add_argument('--R', type=int, default=8)
    ap.add_argument('--steps', type=int, default=100); ap.add_argument('--prior', type=float, default=1.0); ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--tag', default='')
    g = ap.parse_args(); d = pooled(); cv, M = class_variants()
    I, L, names = (d['Ih'], d['Lh'], d['hn']) if g.split == 'held' else (d['It'], d['Lt'], d['tn'])
    p1 = np.exp(L[:, 0]); sel = np.where(p1 < g.thr)[0]; sel = sel[np.argsort(p1[sel], kind='stable')]
    print(g.split, 'uncertain images', len(sel), flush=True)
    for ci, s0 in enumerate(range(0, len(sel), g.chunk)):
        if ci % g.nparts != g.part: continue
        f = os.path.join(OUT2, f'{g.split}{g.tag}_ll_{ci:03d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); ix = sel[s0:s0 + g.chunk]; C = I[ix, :g.K]; n = len(ix)
        X = images(names[ix], 'train' if g.split == 'held' else 'test'); Xi, _ = prep(X)
        pairs = np.array([(k, c) for k in range(n) for c in C[k]])
        rho, S = coarse(Xi, pairs, cv, M, R=g.R, log=False)
        t1 = time.time()
        ll, par = refine(X, pairs[:, 0].repeat(g.R), S.reshape(-1, 6), M, steps=g.steps, prior=g.prior, chunk=4096)
        sh = (n, g.K, g.R)
        np.savez(f + '.tmp.npz', ix=ix, C=C, rho=rho.reshape(n, g.K), ll=ll.reshape(sh), S=S.reshape(n, g.K, g.R, 6),
                 **{k: par[k].reshape(sh).astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear']})
        os.replace(f + '.tmp.npz', f)
        print(f'chunk {ci} n={n} coarse {t1 - t0:.0f}s refine {time.time() - t1:.0f}s', flush=True)
