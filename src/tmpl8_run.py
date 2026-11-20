"""tmpl8 (antialiased renderer, tmpl8_lib.refine8) re-fit of every tmpl5 start (out/tmpl5/<split>_<chunk>.npz) with tmpl7_lib.refine7 (= tmpl6 refine6 cfg a2 +
generator pose priors in the fit: spike-and-slab shear, optional one-sided blur prior). Resumable chunks:
out/tmpl8/<cfg>/<split>_<chunk>.npz
  NT=2 python tmpl8_run.py held --cfg a4 --part 0 --nparts 2"""
import os, sys, argparse, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl5_run import variants5
from tmpl6_lib import EKW
from tmpl8_lib import refine8

HW32 = [(h, w) for h in (3, 5, 7, 9) for w in (2, 4, 6, 8)] + [(h, w) for h in (2, 4, 6, 8) for w in (3, 5, 7, 9)]
F32 = dict(EKW, hw=HW32, logw=np.zeros(len(HW32)))   # cheaper in-fit erasure prior (sides mean 5.5); final score uses EKW (U{2..9})
A2 = dict(kap=0.25, fkw=dict(F32, two='excl'))      # = tmpl6 cfg a2
CFG = {
    'a1': dict(A2, q=1),                 # = tmpl6 cfg a2 (control)
    'a4': dict(A2, q=4),                 # antialiased render, 4x4 supersampling
    'a2q': dict(A2, q=2),
    'k4': dict(A2, q=4, kap=0.12),       # + smaller edge-jitter term
    'p1': dict(A2, q=1, pf=1),           # 3x3 box-prefiltered 96-px mask, point sampled (cheap AA approximation)
    'p2': dict(A2, q=2, pf=1),
}

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test']); ap.add_argument('--cfg', default='a')
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--max_chunks', type=int, default=9999); ap.add_argument('--bench', type=int, default=0); ap.add_argument('--rev', type=int, default=0)
    g = ap.parse_args(); kw = CFG[g.cfg]; d = pooled(); _, M = variants5()
    O6 = P('out', 'tmpl8', g.cfg); os.makedirs(O6, exist_ok=True)
    names = d['hn'] if g.split == 'held' else d['tn']
    fs = sorted(glob.glob(P('out', 'tmpl5', f'{g.split}_[0-9][0-9][0-9].npz')))
    todo = [f for f in fs if int(f[-7:-4]) % g.nparts == g.part and int(f[-7:-4]) < g.max_chunks
            and not os.path.exists(os.path.join(O6, os.path.basename(f)))]
    print(g.split, g.cfg, kw, 'chunks todo', [os.path.basename(f) for f in todo], flush=True)
    def locked(f):   # another live process is on this chunk
        lk = os.path.join(O6, os.path.basename(f) + '.lock')
        if os.path.exists(lk):
            try: os.kill(int(open(lk).read()), 0); return True
            except (OSError, ValueError): pass
        return False
    if g.rev: todo = todo[::-1]
    for f in todo:
        if os.path.exists(os.path.join(O6, os.path.basename(f))) or locked(f): continue
        lk = os.path.join(O6, os.path.basename(f) + '.lock'); open(lk, 'w').write(str(os.getpid()))
        t0 = time.time(); z = np.load(f); ix, img, S = z['ix'], z['img'], z['S']
        if g.bench: img, S = img[:g.bench], S[:g.bench]
        X = images(names[ix], 'train' if g.split == 'held' else 'test')
        ll, par = refine8(X, img, S, M, **kw)
        if g.bench:
            print(f'bench {g.bench} fits {time.time() - t0:.1f}s; mean d(ll+e) vs tmpl5 {np.mean(ll + par["erase"] - z["ll"][:g.bench] - z["erase5"][:g.bench]):.2f}',
                  'median', np.median(ll + par['erase'] - z['ll'][:g.bench] - z['erase5'][:g.bench]), flush=True); break
        out = os.path.join(O6, os.path.basename(f))
        np.savez(out + '.tmp.npz', ix=ix, img=img, cls=z['cls'], S=S, src=z['src'], ll=ll, erase=par['erase'].astype(np.float32),
                 **{k: par[k].astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso']})
        os.replace(out + '.tmp.npz', out); os.remove(lk)
        print(f'{os.path.basename(f)} fits {len(S)} {time.time() - t0:.0f}s', flush=True)
