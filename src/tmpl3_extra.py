"""tmpl3 extra starts for close calls: for uncertain images whose tmpl3-combined top-1 prob (pooled + beta*clip(ll+lam*erase))
is < --pthr, re-run the combined top-NC candidates with R diverse coarse3 starts (best `per_var` NMS poses per variant)
and the post-hoc erasure refine; tmpl3_eval --extra takes the max with the base fit per (image, class).
  NT=2 python tmpl3_extra.py held|test --part 0 --nparts 2   -> out/tmpl3/<split>x_ll_<chunk>.npz (chunks of --chunk images)"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import tmpl3_score as t3
from tmpl3_eval import load_runs, lsm
OUT3 = P('out', 'tmpl3')


def select(split, d, pthr, nc, lam, beta, clip):
    I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
    ix, runs = load_runs(split, 'tmpl3', erase=lam)
    sel, cls = [], []
    for im, (c, l) in zip(ix, runs):
        pos = {cc: j for j, cc in enumerate(I[im])}; s = L[im].copy(); dd = np.maximum(l - l.max(), -clip)
        add = np.full(len(s), beta * dd.min())
        for cc, v in zip(c, dd): add[pos[cc]] = beta * v
        s = lsm((s + add)[None])[0]
        if np.exp(s.max()) >= pthr: continue
        o = np.argsort(-s)[:nc]; sel.append(im); cls.append(I[im][o])
    return np.array(sel), np.array(cls)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--pthr', type=float, default=0.9); ap.add_argument('--nc', type=int, default=3)
    ap.add_argument('--lam', type=float, default=1.25); ap.add_argument('--beta', type=float, default=0.3); ap.add_argument('--clip', type=float, default=7.0)
    ap.add_argument('--R', type=int, default=16); ap.add_argument('--per_var', type=int, default=6); ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--chunk', type=int, default=1000); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    g = ap.parse_args(); d = pooled(); cv, M = class_variants()
    names = d['hn'] if g.split == 'held' else d['tn']
    sel, cls = select(g.split, d, g.pthr, g.nc, g.lam, g.beta, g.clip)
    print(g.split, 'close-call images', len(sel), flush=True)
    for ci, s0 in enumerate(range(0, len(sel), g.chunk)):
        if ci % g.nparts != g.part: continue
        f = os.path.join(OUT3, f'{g.split}x_ll_{ci:03d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); ix = sel[s0:s0 + g.chunk]; C = cls[s0:s0 + g.chunk]; n = len(ix)
        X = images(names[ix], 'train' if g.split == 'held' else 'test'); Xi, _ = t3.prep(X)
        pairs = np.array([(k, c) for k in range(n) for c in C[k]])
        rho, S = t3.coarse3(Xi, pairs, cv, M, R=g.R, per_var=g.per_var); t1 = time.time()
        ll, par = t3.refine3(X, pairs[:, 0].repeat(g.R), S.reshape(-1, 6), M, steps=g.steps, chunk=4096, erase=True)
        sh = (n, g.nc, g.R)
        np.savez(f + '.tmp.npz', ix=ix, C=C, ll=ll.reshape(sh), S=S.reshape(n, g.nc, g.R, 6), erase=par['erase'].reshape(sh).astype(np.float32),
                 **{k: par[k].reshape(sh).astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps']})
        os.replace(f + '.tmp.npz', f)
        print(f'chunk {ci} n={n} coarse {t1 - t0:.0f}s refine {time.time() - t1:.0f}s', flush=True)
