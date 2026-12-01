"""t28: combine the look-alike specialist with the tmpl20 posteriors (tmpl26 config: nh_h10 matrix, alpha_s 0.8).
For every held / test image whose top-2 is {a,b} with both in the specialist subset C (scope C) or {a,b} one of the listed
pairs (scope pairs), the a/b split of their combined mass becomes  z' = w1 * z + w2 * s,  z = La - Lb (posterior),
s = specialist LLR (logit_a - logit_b, averaged over the given specialist tags). Mass of the pair and all other classes kept.
  python -I t28_comb.py --kd ../out/t28/k --tags A,D [--scope pairs]       grid + per-half dSSE vs tmpl26
  python -I t28_comb.py ... --build w1 w2 --ptag tmpl28p                   -> probs/tmpl28p_{unl,test}_top32.npz (+ names)"""
import os, sys, json, argparse, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t28_common import base, score, fmt, score29
from tgap_lib import lognorm
from pipeline import P


def spec_llr(kd, tags, part):
    z = np.load(P('kaggle', 'spec28_ds', 'spec.npz')); sel = z['sh' if part == 'held' else 'st']
    lp = np.mean([np.load(os.path.join(kd, f'{t}_scores.npz'))[part].astype(np.float64) for t in tags], 0)
    return sel, lp, [int(c) for c in z['cls']], [tuple(map(int, p)) for p in z['pairs']]


def apply(I, L, sel, lp, cls, pairs, w1, w2, scope):
    """returns new (I, L) and the rows changed."""
    I = I.copy(); L = L.copy(); cp = {c: k for k, c in enumerate(cls)}; ps = {tuple(sorted(p)) for p in pairs}
    rows = []
    for r, i in enumerate(sel):
        a, b = int(I[i, 0]), int(I[i, 1])
        if a not in cp or b not in cp: continue
        if scope == 'pairs' and tuple(sorted((a, b))) not in ps: continue
        if scope.startswith('list:') and tuple(sorted((a, b))) not in {tuple(sorted(map(int, q.split('-')))) for q in scope[5:].split(',')}: continue
        z = L[i, 0] - L[i, 1]; s = lp[r, cp[a]] - lp[r, cp[b]]; tot = np.logaddexp(L[i, 0], L[i, 1]); z2 = w1 * z + w2 * s
        la, lb = tot - np.logaddexp(0, -z2), tot - np.logaddexp(0, z2)
        if la >= lb: L[i, 0], L[i, 1] = la, lb
        else: L[i, 0], L[i, 1] = lb, la; I[i, 0], I[i, 1] = b, a
        rows.append(i)
    return I, L, np.array(rows, int)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--kd', default=P('out', 't28', 'k')); ap.add_argument('--tags', default='A')
    ap.add_argument('--scope', default='C'); ap.add_argument('--build', nargs=2, type=float, default=None); ap.add_argument('--ptag', default='tmpl28p')
    ap.add_argument('--w1', default='1.0,0.75,0.5'); ap.add_argument('--w2', default='0.0,0.25,0.5,0.75,1.0,1.5')
    g = ap.parse_args(); tags = g.tags.split(',')
    d = base(); ref = score(d); ref29 = score29(); print('tmpl26', fmt(ref), '| tmpl29', fmt(ref29), flush=True)
    Ih0, Lh0 = d['Ih'], lognorm(d['Lh']); It0, Lt0 = d['It'], lognorm(d['Lt'])
    sh, lph, cls, pairs = spec_llr(g.kd, tags, 'held'); st, lpt, _, _ = spec_llr(g.kd, tags, 'test')
    # diagnostics on held images (pseudo-truth conf > 0.99) whose top-2 is in scope and truth in the top-2
    _, _, rows = apply(Ih0, Lh0, sh, lph, cls, pairs, 1, 0, g.scope); _, _, trows = apply(It0, Lt0, st, lpt, cls, pairs, 1, 0, g.scope)
    cp = {c: k for k, c in enumerate(cls)}; r2 = {i: r for r, i in enumerate(sh)}
    ok = [i for i in rows if d['tc'][i] > 0.99 and d['tl'][i] in (Ih0[i, 0], Ih0[i, 1])]
    zp = np.array([Lh0[i, 0] - Lh0[i, 1] for i in ok]); zs = np.array([lph[r2[i], cp[Ih0[i, 0]]] - lph[r2[i], cp[Ih0[i, 1]]] for i in ok])
    y1 = np.array([d['tl'][i] == Ih0[i, 0] for i in ok])
    ll = lambda z: np.mean(np.logaddexp(0, -np.where(y1, z, -z)))
    print(f'scope {g.scope} tags {tags}: held rows in scope {len(rows)} (test {len(trows)}); truth-in-top2 conf>.99 {len(ok)}: '
          f'posterior acc {np.mean((zp > 0) == y1):.3f} ll {ll(zp):.3f} | specialist acc {np.mean((zs > 0) == y1):.3f} ll {ll(zs):.3f} '
          f'| sum acc {np.mean(((zp + zs) > 0) == y1):.3f} ll {ll(zp + zs):.3f}', flush=True)
    pc = {}
    for i, zz, yy in zip(ok, zs, y1):
        k = tuple(sorted((int(Ih0[i, 0]), int(Ih0[i, 1])))); q = pc.setdefault(k, [0, 0, 0]); q[0] += 1; q[1] += (zz > 0) == yy; q[2] += yy
    for k, q in sorted(pc.items(), key=lambda kv: -kv[1][0])[:12]: print(f'   pair {k}: n {q[0]} specialist right {q[1]} posterior right {q[2]}')
    if g.build:
        w1, w2 = g.build
        Ih, Lh, _ = apply(Ih0, Lh0, sh, lph, cls, pairs, w1, w2, g.scope); It, Lt, _ = apply(It0, Lt0, st, lpt, cls, pairs, w1, w2, g.scope)
        e = score(d, Ih, Lh, It, Lt); e9 = score29(Ih, Lh, It, Lt); print(f'build w1 {w1} w2 {w2}: tmpl26-env', fmt(e, ref), '| tmpl29-env', fmt(e9, ref29))
        for s_, I_, L_ in (('unl', Ih, Lh), ('test', It, Lt)):
            np.savez(P('probs', f'{g.ptag}_{s_}_top32.npz'), idx=I_.astype(np.int16), logp=L_.astype(np.float32))
            shutil.copy(P('probs', f'tmpl20_{s_}_names.csv'), P('probs', f'{g.ptag}_{s_}_names.csv'))
        print('wrote probs/%s_*' % g.ptag); return
    W2 = [float(x) for x in g.w2.split(',')]
    for w1 in [float(x) for x in g.w1.split(',')]:
        for w2 in W2:
            if w1 == 1 and w2 == 0: continue
            Ih, Lh, _ = apply(Ih0, Lh0, sh, lph, cls, pairs, w1, w2, g.scope); It, Lt, _ = apply(It0, Lt0, st, lpt, cls, pairs, w1, w2, g.scope)
            e = score(d, Ih, Lh, It, Lt); fx = int(((Ih[:, 0] == d['tl']) & (Ih0[:, 0] != d['tl']) & (d['tc'] > .99)).sum())
            br = int(((Ih[:, 0] != d['tl']) & (Ih0[:, 0] == d['tl']) & (d['tc'] > .99)).sum())
            e9 = score29(Ih, Lh, It, Lt)
            print(f'  w1 {w1} w2 {w2}: 26env {fmt(e, ref)} | 29env {fmt(e9, ref29)} | fixed {fx} broken {br}', flush=True)


if __name__ == '__main__':
    main()
