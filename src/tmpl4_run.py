"""tmpl4 re-fit of the contenders with the wider coarse grid (tmpl4_score.coarse4: +-8 px shifts, per-variant pose NMS).
For every uncertain image (pooled top-1 < --thr), the candidates are the top --nc classes of the tmpl3 combined score
(pooled logp + beta*max(s - max s, -clip), s = ll + lam*erase over all tmpl3 runs), with the template-only best class
forced in; each gets R diverse coarse4 starts + the tmpl3 post-hoc erasure refine. tmpl4_eval takes the per
(image, class) max with the tmpl3 runs. Images are processed in ascending order of tmpl3-combined top-1 (resumable chunks).
  NT=2 python tmpl4_run.py held|test --part 0 --nparts 2 [--tag y]  -> out/tmpl4/<split><tag>_ll_<chunk>.npz"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
import tmpl4_score as t4
OUT4 = P('out', 'tmpl4'); os.makedirs(OUT4, exist_ok=True)


def select(split, d, thr, nc, lam=1.25, beta=0.3, clip=7.0, dirs=None):
    I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
    Fd = feats(split, lam, **({'dirs': dirs} if dirs else {}))
    sel, cls, p = [], [], []
    for im in np.where(np.exp(L[:, 0]) < thr)[0]:
        c, Fm = Fd[int(im)]; s = Fm[:, 0]
        r = rerank(L[im], I[im], c, beta * np.maximum(s - s.max(), -clip)); o = list(I[im][np.argsort(-r)])
        tb = c[s.argmax()]; ch = [tb] + [x for x in o if x != tb]
        ch = sorted(ch[:nc], key=lambda x: o.index(x))
        sel.append(im); cls.append(ch); p.append(np.exp(r.max()))
    sel, cls, p = np.array(sel), np.array(cls), np.array(p); o = np.argsort(p, kind='stable')
    return sel[o], cls[o]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--nc', type=int, default=5)
    ap.add_argument('--R', type=int, default=16); ap.add_argument('--per_var', type=int, default=6)
    ap.add_argument('--can', type=int, default=48); ap.add_argument('--nsh', type=int, default=9)
    ap.add_argument('--chunk', type=int, default=1360); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--tag', default='y'); ap.add_argument('--max_chunks', type=int, default=999)
    g = ap.parse_args(); d = pooled(); cv, M = class_variants()
    names = d['hn'] if g.split == 'held' else d['tn']
    sel, cls = select(g.split, d, g.thr, g.nc)
    print(g.split, 'images', len(sel), flush=True)
    for ci, s0 in enumerate(range(0, len(sel), g.chunk)):
        if ci % g.nparts != g.part or ci >= g.max_chunks: continue
        f = os.path.join(OUT4, f'{g.split}{g.tag}_ll_{ci:03d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); ix = sel[s0:s0 + g.chunk]; C = cls[s0:s0 + g.chunk]; n = len(ix)
        X = images(names[ix], 'train' if g.split == 'held' else 'test'); Xi, _ = t4.prep(X)
        pairs = np.array([(k, c) for k in range(n) for c in C[k]])
        rho, S = t4.coarse4(Xi, pairs, cv, M, R=g.R, per_var=g.per_var, can=g.can, nsh=g.nsh); t1 = time.time()
        ll, par = t4.refine3(X, pairs[:, 0].repeat(g.R), S.reshape(-1, 6), M, chunk=4096, erase=True)
        sh = (n, g.nc, g.R)
        np.savez(f + '.tmp.npz', ix=ix, C=C, ll=ll.reshape(sh), S=S.reshape(n, g.nc, g.R, 6), erase=par['erase'].reshape(sh).astype(np.float32),
                 **{k: par[k].reshape(sh).astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps']})
        os.replace(f + '.tmp.npz', f)
        print(f'chunk {ci} n={n} coarse {t1 - t0:.0f}s refine {time.time() - t1:.0f}s', flush=True)
