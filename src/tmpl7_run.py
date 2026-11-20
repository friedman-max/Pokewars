"""tmpl7 re-fit of every tmpl5 start (out/tmpl5/<split>_<chunk>.npz) with tmpl7_lib.refine7 (= tmpl6 refine6 cfg a2 +
generator pose priors in the fit: spike-and-slab shear, optional one-sided blur prior). Resumable chunks:
out/tmpl7/<cfg>/<split>_<chunk>.npz
  NT=2 python tmpl7_run.py held --cfg s --part 0 --nparts 2"""
import os, sys, argparse, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl5_run import variants5
from tmpl6_lib import EKW
from tmpl7_lib import refine7

HW32 = [(h, w) for h in (3, 5, 7, 9) for w in (2, 4, 6, 8)] + [(h, w) for h in (2, 4, 6, 8) for w in (3, 5, 7, 9)]
F32 = dict(EKW, hw=HW32, logw=np.zeros(len(HW32)))   # cheaper in-fit erasure prior (sides mean 5.5); final score uses EKW (U{2..9})
A2 = dict(kap=0.25, fkw=dict(F32, two='excl'))      # = tmpl6 cfg a2
CFG = {
    's': dict(A2, ssw=0.02, ssp=0.78, ssa=0.3),                     # spike-and-slab shear prior from step .67
    'sb': dict(A2, ssw=0.02, ssp=0.78, ssa=0.3, b0=0.9, ab=20.0),   # + one-sided blur prior
    'b': dict(A2, b0=0.9, ab=20.0),                                 # blur prior only
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test']); ap.add_argument('--cfg', default='a')
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--max_chunks', type=int, default=9999); ap.add_argument('--bench', type=int, default=0)
    g = ap.parse_args(); kw = CFG[g.cfg]; d = pooled(); _, M = variants5()
    O6 = P('out', 'tmpl7', g.cfg); os.makedirs(O6, exist_ok=True)
    names = d['hn'] if g.split == 'held' else d['tn']
    fs = sorted(glob.glob(P('out', 'tmpl5', f'{g.split}_[0-9][0-9][0-9].npz')))
    todo = [f for f in fs if int(f[-7:-4]) % g.nparts == g.part and int(f[-7:-4]) < g.max_chunks
            and not os.path.exists(os.path.join(O6, os.path.basename(f)))]
    print(g.split, g.cfg, kw, 'chunks todo', [os.path.basename(f) for f in todo], flush=True)
    for f in todo:
        t0 = time.time(); z = np.load(f); ix, img, S = z['ix'], z['img'], z['S']
        if g.bench: img, S = img[:g.bench], S[:g.bench]
        X = images(names[ix], 'train' if g.split == 'held' else 'test')
        ll, par = refine7(X, img, S, M, **kw)
        if g.bench:
            print(f'bench {g.bench} fits {time.time() - t0:.1f}s; mean d(ll+e) vs tmpl5 {np.mean(ll + par["erase"] - z["ll"][:g.bench] - z["erase5"][:g.bench]):.2f}',
                  'median', np.median(ll + par['erase'] - z['ll'][:g.bench] - z['erase5'][:g.bench]), flush=True); break
        out = os.path.join(O6, os.path.basename(f))
        np.savez(out + '.tmp.npz', ix=ix, img=img, cls=z['cls'], S=S, src=z['src'], ll=ll, erase=par['erase'].astype(np.float32),
                 **{k: par[k].astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso']})
        os.replace(out + '.tmp.npz', out)
        print(f'{os.path.basename(f)} fits {len(S)} {time.time() - t0:.0f}s', flush=True)
