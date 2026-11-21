"""tmpl9 new-variant fits (= tmpl8_newv.py with the tmpl9 source variants, tmpl9_lib.variants9(--sets), outputs under out/tmpl9,
base default out/tmpl8/a2nv30 = tmpl8 merged fits). Original doc: tmpl8 new-variant fits: for every (image, class) pair in a tmpl5 start chunk (out/tmpl5/<split>_NNN.npz) whose class has
tmpl8 game-version sprite variants (tmpl8_lib.variants8), --R coarse4 starts on those variants, refit with refine8 under
--cfg (tmpl8_run.CFG). Resumable chunks with locks: out/tmpl8/nv_<cfg>/<split>_NNN.npz (same format as tmpl7/tmpl8 runs).
  NT=1 python tmpl8_newv.py fit held --cfg a1 [--rev 1]
  python tmpl8_newv.py merge held --base tmpl6/a2 --nv nv_a1 --out a2nv   -> out/tmpl8/a2nv/<split>_NNN.npz (base + nv rows)
  (score with tmpl8_eval.py --root tmpl8 --cfg a2nv ...)"""
import os, sys, argparse, time, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
import tmpl4_score as t4
from tmpl8_lib import refine8
from tmpl9_lib import variants9
from tmpl8_run import CFG

def pair_gap(zb):
    """(img, cls) -> best start score (ll + 1.2 erase) of the base chunk minus the image's best (<= 0)."""
    s = zb['ll'] + 1.2 * zb['erase']; d = {}; ib = {}
    for i, c, v in zip(zb['img'].tolist(), zb['cls'].tolist(), s.tolist()):
        d[(i, c)] = max(d.get((i, c), -1e18), v); ib[i] = max(ib.get(i, -1e18), v)
    return {k: v - ib[k[0]] for k, v in d.items()}


KEYS = ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['starts', 'fit', 'merge']); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--cfg', default='a1'); ap.add_argument('--R', type=int, default=4); ap.add_argument('--rev', type=int, default=0)
    ap.add_argument('--base', default='tmpl8/a2nv30'); ap.add_argument('--sets', default=None); ap.add_argument('--gap', type=float, default=1e9); ap.add_argument('--odir', default=None); ap.add_argument('--only', default=None); ap.add_argument('--nv', default='nv_a1'); ap.add_argument('--out', default='a2nv')
    g = ap.parse_args()
    fs = sorted(glob.glob(P('out', 'tmpl5', f'{g.split}_[0-9][0-9][0-9].npz')))
    if g.mode == 'merge':
        O = P('out', 'tmpl9', g.out); os.makedirs(O, exist_ok=True)
        for f in fs:
            b = os.path.basename(f); fb = P('out', *g.base.split('/'), b); fn = P('out', 'tmpl9', g.nv, b)
            if not os.path.exists(fb): print('missing base', b); continue
            if not os.path.exists(fn): print('nv missing (base only)', b); fn = fb + '.none'
            zb = np.load(fb); zn = np.load(fn) if os.path.exists(fn) else {k: zb[k][:0] for k in zb.files}
            assert os.path.exists(fn) is False or (zb['ix'] == zn['ix']).all()
            if g.gap < 1e8 and len(zn['ll']):
                pg = pair_gap(zb); keep = np.array([pg.get((int(i), int(c)), -1e9) >= -g.gap for i, c in zip(zn['img'], zn['cls'])])
                zn = {k: zn[k][keep] for k in zn.files if k != 'ix'}
            o = {k: np.concatenate([zb[k], zn[k]]) for k in ['img', 'cls', 'S', 'src', 'll', 'erase'] + KEYS if k in zb.files and k in (zn.files if hasattr(zn, 'files') else zn)}
            if 'aniso' not in zb.files: o['aniso'] = np.concatenate([np.ones(len(zb['ll']), np.float32), zn['aniso']])
            np.savez(os.path.join(O, b), ix=zb['ix'], **o); print(b, len(zb['ll']), '+', len(zn['ll']))
        raise SystemExit
    d = pooled(); cv8, M = variants9(g.sets); kw = CFG[g.cfg]
    names = d['hn'] if g.split == 'held' else d['tn']
    SD = P('out', 'tmpl9', f'nvs_R{g.R}_g{g.gap:g}' + (('_' + g.sets.replace(',', '_')) if g.sets else '')); os.makedirs(SD, exist_ok=True)
    if g.mode == 'starts':   # one coarse4 pass over ALL chunks (renders each new variant once; per-chunk coarse dominated the cost)
        Xs, allp, owner = [], [], []; off = 0
        for ci, f in enumerate(fs):
            z = np.load(f); pg = pair_gap(np.load(P('out', *g.base.split('/'), os.path.basename(f)))) if g.gap < 1e8 else None
            pr = sorted({(int(i), int(c)) for i, c in zip(z['img'], z['cls']) if cv8[int(c)] and (pg is None or pg.get((int(i), int(c)), -1e9) >= -g.gap)})
            Xs.append(images(names[z['ix']], 'train' if g.split == 'held' else 'test'))
            allp += [(off + i, c) for i, c in pr]; owner += [ci] * len(pr); off += len(z['ix'])
        X = np.concatenate(Xs); allp = np.array(allp, np.int64).reshape(-1, 2); owner = np.array(owner); t0 = time.time()
        print('pairs', len(allp), flush=True)
        Xi, _ = t4.prep(X); _, Sn = t4.coarse4(Xi, allp, cv8, M, R=g.R)
        offs = np.cumsum([0] + [len(x) for x in Xs])
        for ci, f in enumerate(fs):
            m = owner == ci; pr = allp[m]
            np.savez(os.path.join(SD, f'{g.split}_{ci:03d}.npz'), img=np.repeat(pr[:, 0] - offs[ci], g.R), cls=np.repeat(pr[:, 1], g.R), S=Sn[m].reshape(-1, 6).astype(np.float32))
        print(f'starts done {time.time() - t0:.0f}s', flush=True); raise SystemExit
    O = P('out', 'tmpl9', g.odir or ('nv_' + g.cfg)); os.makedirs(O, exist_ok=True)
    if g.only: fs = [f for f in fs if os.path.basename(f) in g.only.split(',')]
    if g.rev: fs = fs[::-1]
    for f in fs:
        out = os.path.join(O, os.path.basename(f)); lk = out + '.lock'
        if os.path.exists(out): continue
        if os.path.exists(lk):
            try: os.kill(int(open(lk).read()), 0); continue
            except (OSError, ValueError): pass
        open(lk, 'w').write(str(os.getpid())); t0 = time.time()
        z = np.load(f); ix = z['ix']; X = images(names[ix], 'train' if g.split == 'held' else 'test')
        fst = os.path.join(SD, os.path.basename(f))
        if os.path.exists(fst):   # precomputed starts
            zs = np.load(fst); img, cls, S = zs['img'], zs['cls'], zs['S']; pairs = np.unique(np.c_[img, cls], axis=0) if len(img) else np.zeros((0, 2))
        pg = pair_gap(np.load(P('out', *g.base.split('/'), os.path.basename(f)))) if g.gap < 1e8 and not os.path.exists(fst) else None
        if not os.path.exists(fst): pairs = np.array(sorted({(int(i), int(c)) for i, c in zip(z['img'], z['cls']) if cv8[int(c)] and (pg is None or pg.get((int(i), int(c)), -1e9) >= -g.gap)}), np.int64).reshape(-1, 2)
        if not os.path.exists(fst):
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
