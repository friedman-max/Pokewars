"""tmpl3 candidates 9..16 for uncertain test images (held uses the stored tmpl2 K16 starts: tmpl3_run.py held --k0 8 --K 16 --tag k16).
Fresh tmpl2 coarse (+-90 grid, R starts) + tmpl3 post-hoc erasure refine on pooled candidates I[:, 8:16]; images are processed in
ascending order of pooled top-8 mass, so a partial run covers the images that need it most (tmpl3_eval --k16 <mass thr>
only merges images that were scored). The coarse stage is dominated by rendering every candidate variant, so use big chunks.
  NT=2 python tmpl3_k16.py test --part 0 --nparts 2   -> out/tmpl3/testk16_ll_<chunk>.npz"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import tmpl3_score as t3
from tmpl2_score import coarse
OUT3 = P('out', 'tmpl3')

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--k0', type=int, default=8); ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--R', type=int, default=4); ap.add_argument('--chunk', type=int, default=1000)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--tag', default='k16')
    ap.add_argument('--skip', type=int, default=0, help='skip the first N images of the order (already scored under another tag)')
    g = ap.parse_args(); d = pooled(); cv, M = class_variants()
    I, L, names = (d['Ih'], d['Lh'], d['hn']) if g.split == 'held' else (d['It'], d['Lt'], d['tn'])
    m8 = np.exp(L[:, :g.k0]).sum(1); sel = np.where(np.exp(L[:, 0]) < g.thr)[0]; sel = sel[np.argsort(m8[sel], kind='stable')][g.skip:]
    print(g.split, 'images', len(sel), flush=True)
    for ci, s0 in enumerate(range(0, len(sel), g.chunk)):
        if ci % g.nparts != g.part: continue
        f = os.path.join(OUT3, f'{g.split}{g.tag}_ll_{ci:03d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); ix = sel[s0:s0 + g.chunk]; C = I[ix, g.k0:g.K]; n = len(ix); nK = g.K - g.k0
        X = images(names[ix], 'train' if g.split == 'held' else 'test'); Xi, _ = t3.prep(X)
        pairs = np.array([(k, c) for k in range(n) for c in C[k]])
        rho, S = coarse(Xi, pairs, cv, M, R=g.R, log=False); t1 = time.time()
        ll, par = t3.refine3(X, pairs[:, 0].repeat(g.R), S.reshape(-1, 6), M, chunk=4096, erase=True)
        sh = (n, nK, g.R)
        np.savez(f + '.tmp.npz', ix=ix, C=C, ll=ll.reshape(sh), S=S.reshape(n, nK, g.R, 6), erase=par['erase'].reshape(sh).astype(np.float32),
                 m8=m8[ix], **{k: par[k].reshape(sh).astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps']})
        os.replace(f + '.tmp.npz', f)
        print(f'chunk {ci} n={n} max m8 {m8[ix].max():.4f} coarse {t1 - t0:.0f}s refine {time.time() - t1:.0f}s', flush=True)
