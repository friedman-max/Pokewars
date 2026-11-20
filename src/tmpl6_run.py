"""tmpl6 re-fit of every tmpl5 start (out/tmpl5/<split>_<chunk>.npz: the tmpl3/tmpl4 best starts + new-variant coarse
starts) with tmpl6_lib.refine6 (edge-jitter variance in the likelihood + tmpl5 erasure marginal inside the objective).
Resumable chunks, one output per tmpl5 chunk: out/tmpl6/<cfg>/<split>_<chunk>.npz
  NT=2 python tmpl6_run.py held --cfg a --part 0 --nparts 2
Configs (CFG): kap = edge-jitter sd factor; emarg (in-fit erasure from step .34*steps, 32-size prior in the fit, U{2..9} for the score);
two='excl' (default) = non-double-counting 2-rect marginal (tmpl6_lib.emarg6); see the comments per config."""
import os, sys, argparse, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl5_run import variants5
from tmpl6_lib import refine6, EKW

HW32 = [(h, w) for h in (3, 5, 7, 9) for w in (2, 4, 6, 8)] + [(h, w) for h in (2, 4, 6, 8) for w in (3, 5, 7, 9)]
F32 = dict(EKW, hw=HW32, logw=np.zeros(len(HW32)))   # cheaper in-fit erasure prior (sides mean 5.5); final score uses EKW (U{2..9})
CFG = {
    'a': dict(kap=0.25, fkw=dict(F32, two='indep'), ekw=dict(EKW, two='indep')),   # first run: tmpl5 2-rect formula (double counts; fails)
    'f': dict(kap=0.25),                                # full 64-size erasure prior inside the fit (~1.7x slower)
    'b': dict(kap=0.35, fkw=F32),
    'c': dict(kap=0.25, fkw=F32, shw=0.10),
    'd': dict(kap=0.25, fkw=F32, shw=0.10, bmax=1.3),
    'n2': dict(kap=0.0, emarg=False, ekw=dict(EKW, two='indep')),        # = tmpl5 erase5 exactly
    'n3': dict(kap=0.0, emarg=False),                                     # tmpl5 fit, non-double-counting 2-rect marginal
    'k': dict(kap=0.25, emarg=False),                                     # edge variance in the fit, erasure post hoc
    'a2': dict(kap=0.25, fkw=dict(F32, two='excl')),                      # in-fit erasure, non-double-counting
    'a1': dict(kap=0.25, fkw=dict(F32, pe2=0.0), ekw=dict(EKW, pe2=0.0)), # in-fit erasure, at most one rect
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test']); ap.add_argument('--cfg', default='a')
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--max_chunks', type=int, default=9999); ap.add_argument('--bench', type=int, default=0)
    g = ap.parse_args(); kw = CFG[g.cfg]; d = pooled(); _, M = variants5()
    O6 = P('out', 'tmpl6', g.cfg); os.makedirs(O6, exist_ok=True)
    names = d['hn'] if g.split == 'held' else d['tn']
    fs = sorted(glob.glob(P('out', 'tmpl5', f'{g.split}_[0-9][0-9][0-9].npz')))
    todo = [f for f in fs if int(f[-7:-4]) % g.nparts == g.part and int(f[-7:-4]) < g.max_chunks
            and not os.path.exists(os.path.join(O6, os.path.basename(f)))]
    print(g.split, g.cfg, kw, 'chunks todo', [os.path.basename(f) for f in todo], flush=True)
    for f in todo:
        t0 = time.time(); z = np.load(f); ix, img, S = z['ix'], z['img'], z['S']
        if g.bench: img, S = img[:g.bench], S[:g.bench]
        X = images(names[ix], 'train' if g.split == 'held' else 'test')
        ll, par = refine6(X, img, S, M, **kw)
        if g.bench:
            print(f'bench {g.bench} fits {time.time() - t0:.1f}s; mean d(ll+e) vs tmpl5 {np.mean(ll + par["erase"] - z["ll"][:g.bench] - z["erase5"][:g.bench]):.2f}',
                  'median', np.median(ll + par['erase'] - z['ll'][:g.bench] - z['erase5'][:g.bench]), flush=True); break
        out = os.path.join(O6, os.path.basename(f))
        np.savez(out + '.tmp.npz', ix=ix, img=img, cls=z['cls'], S=S, src=z['src'], ll=ll, erase=par['erase'].astype(np.float32),
                 **{k: par[k].astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso']})
        os.replace(out + '.tmp.npz', out)
        print(f'{os.path.basename(f)} fits {len(S)} {time.time() - t0:.0f}s', flush=True)
