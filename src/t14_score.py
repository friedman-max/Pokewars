"""t14: tmpl12 template source + look-alike fixes.
Base = tmpl12 (a2gx fits + a2gxd deep fits accepted beyond a 10-nat margin, tmpl9 recipe: ll + 1.2 erase - vpen - as_=200 shear pen;
build beta 0.5 clip 7 bk 2 bt 0.9).  Options:
  --vp old|use[:cap[:a]]   variant penalty: old = per kind [0,0,2,2,0,0,0,1,1,0,0]; use = generator usage prior per sprite KIND
                           (oa, home, sg_rgf, v1rbf, ...; Gen I/II and Gen III+ separately) estimated on CONFIDENT TEST images
                           (pooled top-1 p > 0.95; no held truth): pen = log u(oa) - log u(kind), u = (count + a) / N, capped at cap.
  --prec G                 precise look-alike refit (out/tgpu/t14_prec, antialiased renderer, all variants, dense starts):
                           within the confusable set C (t14_sel, --u0/--pmin) the template score difference is replaced by
                           G * precise difference + (1 - G) * old difference (anchored at the old max over C).
  --dense G                same replacement over the pooled top-K (--K, default 8) of images with pooled p1 < 0.98 (truth-blind dense
                           p2 refit, out/tgpu/t14_dense, t14_data.py --pre dense).
  --tie GMAX               identical-silhouette pairs (finizen / palafin-zero): images where both classes' final template scores are
                           within GMAX nats -> out/t14/tie_<tag>.npz, used by tgap2 --tie (pooled posterior split 50/50 in the pair).
Modes: screen (quick held RMSE: tmpl12 pool params, t13 replica, dSSE by half vs tmpl12) / build (writes probs/<tag>_*).
  python -I t14_score.py screen --vp use:8 --prec 1
  python -I t14_score.py build --tag tmpl14 --vp use:8 --prec 1 --tie 1"""
import os, sys, glob, json, pickle, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.special import logsumexp
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
import tmpl12_cal as tc
from pipeline import P

OLD = np.asarray([0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0], np.float32)
META = json.load(open(P('out', 'tmpl9', 'assets', 'variants_meta.json')))['meta']
MK = np.array([m['kind'] for m in META]); VK = vkind9()
TIE_PAIRS = [(236, 523)]   # finizen / palafin-zero: identical oa/home/fd/bd masks (palafin-hero is separate)


def vpen(spec):
    if spec == 'old': return OLD[VK]
    f = spec.split(':'); cap = float(f[1]) if len(f) > 1 else 8.0; a = float(f[2]) if len(f) > 2 else 0.5
    feat = np.load(P('out', 't14', 'feat_test.npz')); z = np.load(P('out', 't13', 'cache_tmpl12.npz'))
    p = np.exp(z['Lt'][:, 0] - logsumexp(z['Lt'], 1)); top = z['It'][:, 0]
    ok = (p[feat['ix']] > 0.95) & (top[feat['ix']] == feat['cls'])
    gen12 = np.array([int(tc.C2D[c]) <= 251 for c in range(1025)]); vg = np.zeros(len(MK), bool)
    for dex, vs in tc.SP9.items(): vg[vs] = int(dex) <= 251
    pen = np.zeros(len(MK), np.float32)
    for g in (True, False):
        m = ok & (gen12[feat['cls']] == g); cnt = collections.Counter(MK[feat['v'][m]]); N = m.sum()
        lu = {k: np.log((cnt.get(k, 0) + a) / N) for k in set(MK[vg == g])}
        for v in np.where(vg == g)[0]: pen[v] = min(max(lu['oa'] - lu[MK[v]], 0.0), cap)
    return pen


def fd(split, vpv, margin=10.0, o=None):
    """dict image -> (classes, scores) with the m<margin> deep merge; IMP image -> (blur,) of the best base row."""
    o = o or t7.parse_pen('as_=200'); D = {}; IMP = {}
    for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o)
        deep = z['src'] >= 3; key = z['img'].astype(np.int64) * 2000 + z['cls']; uk, inv = np.unique(key, return_inverse=True)
        b1 = np.full(len(uk), -np.inf); np.maximum.at(b1, inv[~deep], s[~deep])
        b2 = np.full(len(uk), -np.inf); np.maximum.at(b2, inv[deep], s[deep])
        fin = b1 + np.maximum(b2 - b1 - margin, 0); im = z['ix'][uk // 2000]; cl = uk % 2000
        od = np.argsort(im, kind='stable'); st = np.r_[0, np.where(np.diff(im[od]))[0] + 1, len(od)]
        for a, b in zip(st[:-1], st[1:]): D[int(im[od[a]])] = (cl[od[a:b]], fin[od[a:b]])
        ki = z['img'].astype(np.int64); sb = np.where(deep, -np.inf, s); o2 = np.lexsort((-sb, ki)); f2 = o2[np.r_[True, ki[o2][1:] != ki[o2][:-1]]]
        for j in f2: IMP[int(z['ix'][ki[j]])] = (float(z['blur'][j]),)
    return D, IMP


def prec_fd(split, vpv, o=None, name='t14_prec'):
    o = o or t7.parse_pen('as_=200'); D = {}
    for f in sorted(glob.glob(P('out', 'tgpu', name, f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o)
        key = z['img'].astype(np.int64) * 2000 + z['cls']; uk, inv = np.unique(key, return_inverse=True)
        b = np.full(len(uk), -np.inf); np.maximum.at(b, inv, s)
        for k, v in zip(uk, b): D[(int(z['ix'][k // 2000]), int(k % 2000))] = float(v)
    return D


def apply_prec(Fd, PD, C, G):
    n = 0
    for i, cs in C.items():
        if i not in Fd: continue
        c, s = Fd[i]; pos = {int(x): j for j, x in enumerate(c)}
        cs = [x for x in cs if x in pos and (i, x) in PD]
        if len(cs) < 2: continue
        so = np.array([s[pos[x]] for x in cs]); sp = np.array([PD[(i, x)] for x in cs]); s = s.copy()
        new = so.max() + G * (sp - sp.max()) + (1 - G) * (so - so.max())
        for x, v in zip(cs, new): s[pos[x]] = v
        Fd[i] = (c, s); n += 1
    return n


def tie_rows(Fd, gmax):
    out = []
    for i, (c, s) in Fd.items():
        pos = {int(x): j for j, x in enumerate(c)}
        for a, b in TIE_PAIRS:
            if a in pos and b in pos and abs(s[pos[a]] - s[pos[b]]) <= gmax: out.append((i, a, b))
    return np.array(out, np.int64).reshape(-1, 3)


def tie_eq(I, L, rows, ra=0.5):
    """pooled (I, L): for rows (image, a, b) put the pair's total mass p_a + p_b in ratio ra : 1 - ra."""
    I = I.copy(); L = L.astype(np.float64).copy(); n = 0
    for i, a, b in rows:
        ja = np.where(I[i] == a)[0]; jb = np.where(I[i] == b)[0]
        if not len(ja) or not len(jb): continue
        t = np.logaddexp(L[i, ja[0]], L[i, jb[0]]); L[i, ja[0]] = t + np.log(ra); L[i, jb[0]] = t + np.log(1 - ra); n += 1
    o = np.argsort(-L, 1); return np.take_along_axis(I, o, 1), np.take_along_axis(L, o, 1).astype(np.float32), n


def make(g, d):
    vpv = vpen(g.vp); out = {}
    for split in ('held', 'test'):
        Fd, IMP = fd(split, vpv); n = 0
        if g.prec >= 0:
            from t14_sel import sel
            PD = prec_fd(split, vpv)
            I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
            z = np.load(P('out', 't13', 'cache_tmpl12.npz')); Ic, Lc = (z['Ih'], z['Lh']) if split == 'held' else (z['It'], z['Lt'])
            scope = np.zeros(len(Ic), bool); scope[list(Fd.keys())] = True
            C = sel(Ic, Lc, scope, 5, g.pmin, g.u0); n = apply_prec(Fd, PD, C, g.prec)
        if g.dense >= 0:   # truth-blind dense p2 refit of the pooled top-K (images with pooled p1 < 0.98), t14_data.py --pre dense
            Cd = pickle.load(open(P('out', 't14', f'sel_dense_{split}.pkl'), 'rb'))['C']
            Cd = {i: c[:g.K] for i, c in Cd.items()}; n += apply_prec(Fd, prec_fd(split, vpv, name='t14_dense'), Cd, g.dense)
        t7.IMP.clear(); t7.IMP.update(IMP)
        IR, LR = tc.build(split, d, Fd, g.beta, g.clip, g.bk, 0, 0.9)
        out[split] = (IR, LR, tie_rows(Fd, g.tie) if g.tie >= 0 else None, n)
        print(f'{split}: prec-replaced images {n}' + (f', tie rows {len(out[split][2])}' if g.tie >= 0 else ''), flush=True)
    return out


def screen(out, ra=0.5):
    from pool2 import load_sources, combine
    from tgap2 import load_params, mapped_test
    from t13_erran import load, run, hs as fmt
    tags = ['tmpl12']; hs, _ = load_sources(tags, 'held'); ts, _ = load_sources(tags, 'test')
    hs[1] = out['held'][:2]; ts[1] = out['test'][:2]
    prm = load_params(tags); tsm, _ = mapped_test(tags, hs, ts, 'auto', 0.03)
    It, Lt = combine(tsm, 'loglin', prm); Ih, Lh = combine(hs, 'loglin', prm)
    if out['held'][2] is not None:
        Ih, Lh, nh = tie_eq(Ih, Lh, out['held'][2], ra); It, Lt, nt = tie_eq(It, Lt, out['test'][2], ra)
    d = load(tags); y = d['y']; p0 = run(d); e0 = (p0 - y) ** 2
    p = run(dict(d, It=It, Lt=Lt), Ih, Lh); e = (p - y) ** 2; de = e - e0
    tl = d['tl']; acc = np.mean(Ih[:, 0] == tl)
    print(f'held {fmt(p, y)}  dSSE {de.sum():+.1f} (halves {de[0::2].sum():+.1f} / {de[1::2].sum():+.1f})  top1 acc {acc:.4f} (base {np.mean(d["Ih"][:, 0] == tl):.4f})', flush=True)
    return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['screen', 'build'])
    ap.add_argument('--vp', default='old'); ap.add_argument('--prec', type=float, default=-1); ap.add_argument('--tie', type=float, default=-1)
    ap.add_argument('--u0', type=float, default=0.75); ap.add_argument('--pmin', type=float, default=0.003)
    ap.add_argument('--beta', type=float, default=0.5); ap.add_argument('--clip', type=float, default=7.0); ap.add_argument('--bk', type=float, default=2.0)
    ap.add_argument('--dense', type=float, default=-1); ap.add_argument('--K', type=int, default=8)
    ap.add_argument('--tag', default='tmpl14'); ap.add_argument('--ra', type=float, default=0.5)
    g = ap.parse_args(); print(vars(g), flush=True)
    from tmpl_lib import pooled
    d = pooled(); out = make(g, d)
    if g.mode == 'screen': screen(out, g.ra)
    else:
        for split, tag in (('held', 'unl'), ('test', 'test')):
            IR, LR, tr, _ = out[split]
            np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
            pd.DataFrame({'image': d['hn'] if split == 'held' else d['tn']}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        if g.tie >= 0: np.savez(P('out', 't14', f'tie_{g.tag}.npz'), held=out['held'][2], test=out['test'][2], ra=g.ra)
        print('written probs/' + g.tag + '_*' + (f' and out/t14/tie_{g.tag}.npz' if g.tie >= 0 else ''))
