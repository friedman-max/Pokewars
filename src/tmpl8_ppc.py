"""tmpl8 margin check on the template-error set: for held images where the template preferred a wrong class (tmpl5 diag rows,
truth vs template-top rival) and controls (truth vs runner-up), re-fit the best K tmpl5 starts of each class with refine8
under several configs and compare the truth margin  s(truth) - s(rival),  s = max_start ll + lam*erase - vpen.
  NT=1 python tmpl8_ppc.py --cfgs a1,a4 --nerr 150 --nctl 60  -> out/tmpl8/ppc_<tag>.npz"""
import os, sys, argparse, glob, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl5_run import variants5
from tmpl5_eval import vkind5
from tmpl8_lib import refine8, variants8, vkind8
import tmpl4_score as t4
from tmpl8_run import CFG

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cfgs', default='a1,a4'); ap.add_argument('--nerr', type=int, default=150)
    ap.add_argument('--nctl', type=int, default=60); ap.add_argument('--K', type=int, default=8); ap.add_argument('--tag', default='a')
    ap.add_argument('--lam', type=float, default=1.2); ap.add_argument('--newv', type=int, default=0); ap.add_argument('--vp8', default='2,2')
    g = ap.parse_args(); d = pooled(); cv8, M = variants8(); vk = vkind8(); vp = np.array([0, 0, 2, 2, 0, 0, 0] + [float(v) for v in g.vp8.split(',')], np.float32)
    R = np.load(P('out', 'tmpl5', 'diag_rows.npy')); rng = np.random.default_rng(0)
    err = np.where((R[:, 3] != R[:, 1]) & ~np.isnan(R[:, 4]))[0]; err = rng.choice(err, min(g.nerr, len(err)), replace=False)
    ctl = np.where((R[:, 3] == R[:, 1]))[0]; ctl = rng.choice(ctl, g.nctl, replace=False)
    rows = [(int(R[j, 0]), int(R[j, 1]), int(R[j, 3]), 1) for j in err]
    want = {(im, c) for im, t, w, _ in rows for c in (t, w)}; ctl_ims = {int(R[j, 0]): int(R[j, 1]) for j in ctl}
    ims = sorted({r[0] for r in rows} | set(ctl_ims)); X = images(d['hn'][ims], 'train'); pos = {im: k for k, im in enumerate(ims)}
    # collect starts
    st = {}
    for f in sorted(glob.glob(P('out', 'tmpl5', 'held_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s5 = z['ll'] + z['erase5']
        for i in range(len(z['S'])):
            im = int(z['ix'][z['img'][i]]); c = int(z['cls'][i])
            if (im, c) in want or im in ctl_ims: st.setdefault((im, c), []).append((s5[i], z['S'][i]))
    # controls: truth vs best other class by tmpl5 score
    for im, t in ctl_ims.items():
        oth = [(max(v[0] for v in st[(i2, c)]), c) for (i2, c) in st if i2 == im and c != t]
        if not oth or (im, t) not in st: continue
        rows.append((im, t, max(oth)[1], 0))
    rows = [r for r in rows if (r[0], r[1]) in st and (r[0], r[2]) in st]
    keys = sorted({(r[0], c) for r in rows for c in r[1:3]}); img, S, kid = [], [], []
    for k, key in enumerate(keys):
        v = sorted(st[key], key=lambda a: -a[0])[:g.K]
        for _, s in v: img.append(pos[key[0]]); S.append(s); kid.append(k)
    if g.newv:   # coarse4 starts on the new (game-version sprite) variants
        pn = [(pos[key[0]], key[1], k) for k, key in enumerate(keys) if cv8[key[1]]]
        if pn:
            Xi, _ = t4.prep(X); pa = np.array([(a, b) for a, b, _ in pn]); _, Sn = t4.coarse4(Xi, pa, cv8, M, R=4)
            for (a, b, k), ss in zip(pn, Sn):
                for s_ in ss: img.append(a); S.append(s_); kid.append(k)
        print('new-variant pairs', len(pn), flush=True)
    img, S, kid = np.array(img), np.array(S, np.float32), np.array(kid)
    print('rows', len(rows), 'keys', len(keys), 'fits', len(S), flush=True)
    out = dict(rows=np.array(rows))
    for c in g.cfgs.split(','):
        t0 = time.time(); ll, par = refine8(X, img, S, M, **CFG[c])
        sc = ll + g.lam * par['erase'] - vp[vk[S[:, 0].astype(int)]]
        best = np.full(len(keys), -np.inf); np.maximum.at(best, kid, sc); kd = {key: best[k] for k, key in enumerate(keys)}
        bv = np.zeros(len(keys), np.int64)
        for i_ in np.argsort(sc): bv[kid[i_]] = int(S[i_, 0])
        out['keys_' + c] = np.array(keys); out['bvid_' + c] = bv
        gap = np.array([kd[(r[0], r[1])] - kd[(r[0], r[2])] for r in rows]); out['gap_' + c] = gap
        e = np.array([r[3] for r in rows]) == 1
        print(f'{c}: {time.time() - t0:.0f}s  err rows: median gap {np.median(gap[e]):+.2f} truth wins {np.mean(gap[e] > 0):.3f}  '
              f'ctl: median {np.median(gap[~e]):+.2f} wins {np.mean(gap[~e] > 0):.3f}', flush=True)
        np.savez(P('out', 'tmpl8', f'ppc_{g.tag}.npz'), **out)
    c0 = g.cfgs.split(',')[0]
    for c in g.cfgs.split(',')[1:]:
        dd = out['gap_' + c] - out['gap_' + c0]; print(c, 'vs', c0, 'err: mean d', dd[e].mean().round(2), 'flips to truth', int(((out['gap_' + c] > 0) & (out['gap_' + c0] <= 0) & e).sum()),
                                            'flips away', int(((out['gap_' + c] <= 0) & (out['gap_' + c0] > 0) & e).sum()), '| ctl mean d', dd[~e].mean().round(2))
