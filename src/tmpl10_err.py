"""tmpl10: breakdown of the remaining held template errors under tmpl9 (root tmpl9, cfg a2sg100r2, tmpl9 eval recipe).
Scope = held images with pooled CNN p1 < .99 and v3 pseudo-truth conf > .99 (= the tmpl proxy scope).
Template error = template-only argmax (score ll + 1.2 erase - vpen - shear pen) != truth. For each error:
  gen (truth dex <=151 I, <=251 II, else later), truth scored? (truth in the image's template candidate set),
  margin = s(truth) - s(best), base gap = truth behind the best in tmpl8 base fits (tmpl9 variants only fitted within 100),
  sil = max centred-mask IoU between any truth variant and any winner variant (identical silhouettes ~ >= .9), same species.
  python tmpl10_err.py [--cfg a2sg100r2] -> out/tmpl10/err_<cfg>.npz + printed table"""
import os, sys, argparse, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tmpl_lib import pooled, truth_held
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from tmpl9_newv import pair_gap
from pipeline import P
import glob


def centred(m):
    m = m.astype(np.float32) / max(float(m.max()), 1e-6)
    ys, xs = np.nonzero(m > 0.5)
    if not len(ys): return np.zeros((96, 96), bool)
    cy, cx = int(round(ys.mean())), int(round(xs.mean()))
    return np.roll(np.roll(m > 0.5, 48 - cy, 0), 48 - cx, 1)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--root', default='tmpl9'); ap.add_argument('--cfg', default='a2sg100r2')
    ap.add_argument('--base', default='tmpl8/a2nv30')
    g = ap.parse_args(); d = pooled()
    vp = [0, 0, 2, 2] + [0, 0, 0, 1, 1, 0, 0]
    Fd = t7.feats7('held', g.root, g.cfg, 1.2, vp, 'as_=200')
    tl, tc = truth_held(d['hn']); n = len(tl)
    scope = (tc > 0.99) & (np.exp(d['Lh'][:, 0]) < 0.99)
    c2d = np.load(P('out', 'provenance', 'assets', 'class_to_dex_checked.npy'))
    sp9 = {int(k): v for k, v in json.load(open(P('out', 'tmpl9', 'assets', 'species_variants.json'))).items()}
    meta = json.load(open(P('out', 'tmpl9', 'assets', 'variants_meta.json')))['meta']
    M = np.load(P('out', 'tmpl9', 'assets', 'masks.npz'))['masks']
    # base gap of truth (tmpl8 fits, before tmpl9 variants) from base chunks
    bg = {}
    for f in sorted(glob.glob(P('out', *g.base.split('/'), 'held_[0-9][0-9][0-9].npz'))):
        z = np.load(f); pg = pair_gap(z)
        for (i, c), v in pg.items(): bg[(int(z['ix'][i]), c)] = v
    rows = []; cache = {}
    def cm(c):
        if c not in cache: cache[c] = [centred(M[v]) for v in sp9[int(c2d[c])]]
        return cache[c]
    ft = np.load(P('probs', 'tmpl9_unl_top32.npz'))['idx'][:, 0]; hn9 = __import__('pandas').read_csv(P('probs', 'tmpl9_unl_names.csv')).iloc[:, 0].values
    pos = {x: i for i, x in enumerate(hn9)}; ft = ft[np.array([pos[x] for x in d['hn']])]
    print(f'final tmpl9 source errors in scope: {(ft[scope] != tl[scope]).sum()} / {scope.sum()}; pooled CNN errors {(d["Ih"][scope, 0] != tl[scope]).sum()}')
    for im in np.where(scope)[0]:
        c, s = Fd[int(im)]; t = int(tl[im]); top = int(c[s.argmax()])
        fin = int(d['Ih'][im, 0])
        if top == t: continue
        has = t in set(c.tolist()); mg = float(s[c == t][0] - s.max()) if has else np.nan
        sil = max((a & b).sum() / max((a | b).sum(), 1) for a in cm(t) for b in cm(top))
        rows.append((im, t, top, c2d[t], c2d[top], has, mg, bg.get((int(im), t), np.nan), sil, len(c)))
    R = np.array(rows, np.float64)
    np.savez(P('out', 'tmpl10', f'err_{g.cfg}.npz'), R=R, cols=np.array(['im', 't', 'top', 'dt', 'dw', 'has', 'mg', 'bg', 'sil', 'nc']))
    print(f'scope {scope.sum()} template errors {len(R)} ({len(R) / scope.sum():.3%})')
    gen = np.where(R[:, 3] <= 151, 'I', np.where(R[:, 3] <= 251, 'II', 'III+'))
    for gname in ['I', 'II', 'III+', 'all']:
        m = gen == gname if gname != 'all' else np.ones(len(R), bool); r = R[m]
        notsc = r[:, 5] == 0; mg = r[:, 6]; outg = (~notsc) & (r[:, 7] < -100); same = r[:, 3] == r[:, 4]; sil = r[:, 8] >= 0.9
        print(f'gen {gname:4s} n {m.sum():4d}  truth unscored {notsc.sum():3d}  base-gap>100 {outg.sum():3d}  same species {same.sum():3d}  '
              f'sil>=.9 {(sil & ~same).sum():3d}  margin quantiles (scored) {np.round(np.nanpercentile(mg, [10, 25, 50, 75, 90]), 1)}  '
              f'margin>-5 {(mg > -5).sum()} -5..-30 {((mg <= -5) & (mg > -30)).sum()} <-30 {(mg <= -30).sum()}')
