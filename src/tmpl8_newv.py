"""tmpl8 new-variant fits: for every (image, class) pair in a tmpl5 start chunk (out/tmpl5/<split>_NNN.npz) whose class has
tmpl8 game-version sprite variants (tmpl8_lib.variants8), --R coarse4 starts on those variants, refit with refine8 under
--cfg (tmpl8_run.CFG). Resumable chunks with locks: out/tmpl8/nv_<cfg>/<split>_NNN.npz (same format as tmpl7/tmpl8 runs).
  NT=1 python tmpl8_newv.py fit held --cfg a1 [--rev 1]
  python tmpl8_newv.py merge held --base tmpl6/a2 --nv nv_a1 --out a2nv   -> out/tmpl8/a2nv/<split>_NNN.npz (base + nv rows)
  (score with tmpl8_eval.py --root tmpl8 --cfg a2nv ...)"""
import os, sys, argparse, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
import tmpl4_score as t4
from tmpl8_lib import refine8, variants8
from tmpl8_run import CFG

KEYS = ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['fit', 'merge']); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--cfg', default='a1'); ap.add_argument('--R', type=int, default=4); ap.add_argument('--rev', type=int, default=0)
    ap.add_argument('--base', default='tmpl6/a2'); ap.add_argument('--nv', default='nv_a1'); ap.add_argument('--out', default='a2nv')
    g = ap.parse_args()
    fs = sorted(glob.glob(P('out', 'tmpl5', f'{g.split}_[0-9][0-9][0-9].npz')))
    if g.mode == 'merge':
        O = P('out', 'tmpl8', g.out); os.makedirs(O, exist_ok=True)
        for f in fs:
            b = os.path.basename(f); fb = P('out', *g.base.split('/'), b); fn = P('out', 'tmpl8', g.nv, b)
            if not (os.path.exists(fb) and os.path.exists(fn)): print('missing', b); continue
            zb, zn = np.load(fb), np.load(fn); assert (zb['ix'] == zn['ix']).all()
            o = {k: np.concatenate([zb[k], zn[k]]) for k in ['img', 'cls', 'S', 'src', 'll', 'erase'] + KEYS if k in zb.files and k in zn.files}
            if 'aniso' not in zb.files: o['aniso'] = np.concatenate([np.ones(len(zb['ll']), np.float32), zn['aniso']])
            np.savez(os.path.join(O, b), ix=zb['ix'], **o); print(b, len(zb['ll']), '+', len(zn['ll']))
        raise SystemExit
    d = pooled(); cv8, M = variants8(); kw = CFG[g.cfg]
    O = P('out', 'tmpl8', 'nv_' + g.cfg); os.makedirs(O, exist_ok=True)
    names = d['hn'] if g.split == 'held' else d['tn']
    if g.rev: fs = fs[::-1]
    for f in fs:
        out = os.path.join(O, os.path.basename(f)); lk = out + '.lock'
        if os.path.exists(out): continue
        if os.path.exists(lk):
            try: os.kill(int(open(lk).read()), 0); continue
            except (OSError, ValueError): pass
        open(lk, 'w').write(str(os.getpid())); t0 = time.time()
        z = np.load(f); ix = z['ix']; X = images(names[ix], 'train' if g.split == 'held' else 'test')
        pairs = np.array(sorted({(int(i), int(c)) for i, c in zip(z['img'], z['cls']) if cv8[int(c)]}), np.int64).reshape(-1, 2)
        img, cls, S = [], [], []
        if len(pairs):
            Xi, _ = t4.prep(X); _, Sn = t4.coarse4(Xi, pairs, cv8, M, R=g.R)
            for (i, c), ss in zip(pairs, Sn):
                for st in ss: img.append(i); cls.append(c); S.append(st)
        img, cls, S = np.array(img, np.int64), np.array(cls, np.int64), np.array(S, np.float32).reshape(-1, 6)
        if len(S): ll, par = refine8(X, img, S, M, **kw)
        else: ll, par = np.zeros(0, np.float32), {k: np.zeros(0, np.float32) for k in KEYS + ['erase']}
        np.savez(out + '.tmp.npz', ix=ix, img=img.astype(z['img'].dtype), cls=cls.astype(z['cls'].dtype), S=S, src=np.full(len(S), 2, z['src'].dtype),
                 ll=ll, erase=par['erase'].astype(np.float32), **{k: par[k].astype(np.float32) for k in KEYS})
        os.replace(out + '.tmp.npz', out); os.remove(lk)
        print(f'{os.path.basename(f)} pairs {len(pairs)} fits {len(S)} {time.time() - t0:.0f}s', flush=True)
