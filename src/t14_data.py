"""t14 precise look-alike refit inputs (kaggle/tgpu/ds/prec_<split>.npz, kernel job prec:<split>:p2:R<r>:N<n>:P<p>).
Pairs = confusable sets C (t14_sel.sel on the tmpl12 pooled posterior, K 5, pmin 0.003, IoU u0 0.75) plus, on held only,
ANALYSIS pairs (image, pseudo-truth) / (image, top1) of the wrong held images (diagnosis only, never used for scoring).
Starts per pair: kernel coarse search over ALL variants (R/N/P) + explicit starts from the pair's a2gxd fits: the best row of each of
its top --nv variants (exact pose) + --nj1 jitters of the best row + --nj2 jitters of each other variant-best row.
Writes out/t14/sel_<split>.pkl = {'C': {pooled image: [classes]}, 'A': set of (pooled image, class)} and the ds file.
  python -I t14_data.py"""
import os, sys, glob, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from pipeline import P
from t14_sel import sel

VP = np.asarray([0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0], np.float32)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--u0', type=float, default=0.75); ap.add_argument('--pmin', type=float, default=0.003)
    ap.add_argument('--pre', default='prec', help="prec: confusable sets (+ held analysis pairs); dense: pooled top-K of images with pooled p1 < --p1")
    ap.add_argument('--K', type=int, default=8); ap.add_argument('--p1', type=float, default=0.98); ap.add_argument('--splits', default='held,test')
    ap.add_argument('--nv', type=int, default=4); ap.add_argument('--nj1', type=int, default=6); ap.add_argument('--nj2', type=int, default=2)
    g = ap.parse_args(); rng = np.random.default_rng(14)
    from t13_erran import load
    d = load(['tmpl12']); vk = vkind9(); o = t7.parse_pen('as_=200')
    for split in g.splits.split(','):
        ds = np.load(P('kaggle', 'tgpu', 'ds', f'{split}.npz')); ch = ds['chunk']; dix = ds['ix']
        pos = {int(i): k for k, i in enumerate(dix)}; scope = np.zeros(len(d['hn']) if split == 'held' else len(d['It']), bool); scope[dix] = True
        I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
        if g.pre == 'dense':
            from scipy.special import logsumexp
            p1 = np.exp(L[:, 0] - logsumexp(L, 1)); C = {int(i): [int(c) for c in I[i, :g.K]] for i in np.where(scope & (p1 < g.p1))[0]}; A = set()
        else: C = sel(I, L, scope, 5, g.pmin, g.u0); A = set()
        if split == 'held' and g.pre == 'prec':
            wrong = np.where((I[:, 0] != d['tl']) & (d['tc'] > 0.99) & scope)[0]
            for i in wrong: A.add((int(i), int(d['tl'][i]))); A.add((int(i), int(I[i, 0])))
        pairs = sorted(set((i, c) for i, cs in C.items() for c in cs) | A)
        pickle.dump({'C': C, 'A': A}, open(P('out', 't14', f'sel{"" if g.pre == "prec" else "_" + g.pre}_{split}.pkl'), 'wb'))
        want = {pos[i] * 2000 + c for i, c in pairs}
        JI, JC, JS = [], [], []; nfit = 0
        for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
            c0 = int(f[-7:-4]); off = int(np.where(ch == c0)[0].min()); z = np.load(f)
            key = (z['img'].astype(np.int64) + off) * 2000 + z['cls']; m = np.isin(key, list(want))
            if not m.any(): continue
            r = np.where(m)[0]; s = (z['ll'] + 1.2 * z['erase'] - VP[vk[z['S'][:, 0].astype(np.int64)]] - t7.penfun(z, o))[r]
            k2 = key[r] * 20000 + z['S'][r, 0].astype(np.int64)            # best row per (pair, variant)
            od = np.lexsort((-s, k2)); fv = od[np.r_[True, k2[od][1:] != k2[od][:-1]]]
            kp = key[r][fv]; sv = s[fv]
            for k in np.unique(kp):
                rows = r[fv[kp == k]][np.argsort(-sv[kp == k])][:g.nv]; nfit += 1
                for j, rr in enumerate(rows):
                    nj = g.nj1 if j == 0 else g.nj2
                    base = np.array([z['S'][rr, 0], z['S'][rr, 1], z['ang'][rr], z['scale'][rr], z['tx'][rr], z['ty'][rr]], np.float64)
                    J = np.repeat(base[None], nj + 1, 0); n = nj
                    J[1:, 2] = np.clip(J[1:, 2] + rng.normal(0, 7, n), -94, 94); J[1:, 3] = np.clip(J[1:, 3] * np.exp(rng.normal(0, 0.08, n)), 0.63, 1.44)
                    J[1:, 4] = np.clip(J[1:, 4] + rng.normal(0, 1.3, n), -8.9, 8.9); J[1:, 5] = np.clip(J[1:, 5] + rng.normal(0, 1.3, n), -8.9, 8.9)
                    J[0, 2:] = [np.clip(J[0, 2], -94, 94), np.clip(J[0, 3], 0.63, 1.44), np.clip(J[0, 4], -8.9, 8.9), np.clip(J[0, 5], -8.9, 8.9)]
                    JI.append(np.full(nj + 1, k // 2000)); JC.append(np.full(nj + 1, k % 2000)); JS.append(J.astype(np.float32))
        pr = np.array([(pos[i], c) for i, c in pairs], np.int32).reshape(-1, 2)
        out = dict(pairs=pr, js_img=np.concatenate(JI).astype(np.int32), js_cls=np.concatenate(JC).astype(np.int16), js_S=np.concatenate(JS),
                   ex_img=np.zeros(0, np.int32), ex_S=np.zeros((0, 6), np.float32))
        np.savez_compressed(P('kaggle', 'tgpu', 'ds', f'{g.pre}_{split}.npz'), **out)
        print(split, f'C images {len(C)} analysis pairs {len(A)} pairs {len(pr)} (with a2gxd fits {nfit}) explicit starts {len(out["js_S"])}', flush=True)
