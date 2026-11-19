"""tmpl3: re-fit the tmpl2 candidates with the random-erasing marginal (tmpl3_score.refine3), reusing the coarse starts
stored in out/tmpl2/<split>_ll_*.npz (no coarse stage), chunk by chunk (resumable, same chunk ids as tmpl2).
  NT=2 python tmpl3_run.py held --K 8 --R 4 --mode emarg --part 0 --nparts 2 [--tag X]  -> out/tmpl3/<split><tag>_ll_<chunk>.npz
modes: post  = tmpl2 fit + post-hoc erasure marginal; emarg = erasure marginal inside the fit objective (after warm-up).
--extra N: for images whose final top-2 template margin < --close nats (or whose top-2 involve the pooled top-2),
           add N diverse coarse3 starts for those two candidates and keep the max (ll+erase)."""
import os, sys, argparse, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import tmpl3_score as t3
OUT3 = P('out', 'tmpl3'); os.makedirs(OUT3, exist_ok=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--K', type=int, default=8); ap.add_argument('--R', type=int, default=4); ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--mode', default='emarg', choices=['post', 'emarg']); ap.add_argument('--ewarm', type=float, default=0.34)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--tag', default='')
    ap.add_argument('--only', default=None, help='comma list of chunk ids')
    ap.add_argument('--k0', type=int, default=0, help='score candidates k0..K-1 of the stored tmpl2 starts (e.g. --k0 8 --K 16 --tag k16 on held)')
    g = ap.parse_args(); d = pooled(); cv, M = class_variants()
    names = d['hn'] if g.split == 'held' else d['tn']
    fs = sorted(glob.glob(P('out', 'tmpl2', f'{g.split}_ll_[0-9][0-9][0-9].npz')))
    for f2 in fs:
        ci = int(f2[-7:-4])
        if ci % g.nparts != g.part or (g.only and ci not in [int(c) for c in g.only.split(',')]): continue
        f = os.path.join(OUT3, f'{g.split}{g.tag}_ll_{ci:03d}.npz')
        if os.path.exists(f): continue
        t0 = time.time(); z = np.load(f2); ix = z['ix']; C = z['C'][:, g.k0:g.K]; S = z['S'][:, g.k0:g.K, :g.R]; n = len(ix)
        X = images(names[ix], 'train' if g.split == 'held' else 'test')
        nK = g.K - g.k0; img = np.repeat(np.arange(n), nK * g.R)
        ll, par = t3.refine3(X, img, S.reshape(-1, 6), M, steps=g.steps, chunk=4096, erase=True, emarg=g.mode == 'emarg', ewarm=g.ewarm)
        sh = (n, nK, g.R)
        np.savez(f + '.tmp.npz', ix=ix, C=C, ll=ll.reshape(sh), S=S, erase=par['erase'].reshape(sh).astype(np.float32),
                 **{k: par[k].reshape(sh).astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps']})
        os.replace(f + '.tmp.npz', f)
        print(f'chunk {ci} n={n} refine {time.time() - t0:.0f}s', flush=True)
