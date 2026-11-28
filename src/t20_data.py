"""t20 dense refit round 3 (kaggle/tgpu/ds/dense3_<split>.npz, kernel job dense3:<split>:p2:R<r>:N<n>:P<p>). Copy of t19_data.py with:
  scope = images with tmpl12 OR tmpl18d OR tmpl19a p1 < --p1; candidates = union of their top-K; minus pairs already in t14 dense AND t19 dense2;
  extra starts for the +-90 deg region: for each pair's best a2gxd row, the sign-mirrored angle and (if |ang| > 60) +-88 at the same scale/shift.
Old doc:
Scope: template-scope images with tmpl12 pooled p1 < --p1 OR tmpl18d p1 < --p1; candidates: union of tmpl12 top-K and tmpl18d top-K,
MINUS the (image, class) pairs already fitted by the t14/t18 dense refit (out/t14/sel_dense_<split>.pkl; out/tgpu/t14_dense).
Starts: identical recipe to t14_data.py --pre dense (coarse R16 N16 P3 in the kernel + a2gxd variant-best rows and jitters).
  python -I t19_data.py [--p1 0.995 --K 16]   -> out/t19/sel_dense2_<split>.pkl, kaggle/tgpu/ds/dense2_<split>.npz"""
import os, sys, glob, argparse, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from pipeline import P
from scipy.special import logsumexp

VP = np.asarray([0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0], np.float32)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--K', type=int, default=32); ap.add_argument('--p1', type=float, default=0.999); ap.add_argument('--maxpairs', type=int, default=0)
    ap.add_argument('--splits', default='held,test'); ap.add_argument('--count', type=int, default=0)
    ap.add_argument('--nv', type=int, default=4); ap.add_argument('--nj1', type=int, default=6); ap.add_argument('--nj2', type=int, default=2)
    g = ap.parse_args(); rng = np.random.default_rng(20); os.makedirs(P('out', 't20'), exist_ok=True)
    from t13_erran import load
    d = load(['tmpl12']); vk = vkind9(); o = t7.parse_pen('as_=200')
    for split in g.splits.split(','):
        ds = np.load(P('kaggle', 'tgpu', 'ds', f'{split}.npz')); ch = ds['chunk']; dix = ds['ix']
        pos = {int(i): k for k, i in enumerate(dix)}; I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
        scope = np.zeros(len(I), bool); scope[dix] = True
        nm = 'unl' if split == 'held' else 'test'
        z8 = np.load(P('probs', f'tmpl18d_{nm}_top32.npz')); I8, L8 = z8['idx'].astype(np.int64), z8['logp']
        names = pd.read_csv(P('probs', f'tmpl18d_{nm}_names.csv')).iloc[:, 0].values
        ref = d['hn'] if split == 'held' else pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values
        assert (names == ref).all()
        p1 = np.exp(L[:, 0] - logsumexp(L, 1)); q1 = np.exp(L8[:, 0] - logsumexp(L8, 1))
        z9 = np.load(P('probs', f'tmpl19a_{nm}_top32.npz')); I9, L9 = z9['idx'].astype(np.int64), z9['logp']
        assert (pd.read_csv(P('probs', f'tmpl19a_{nm}_names.csv')).iloc[:, 0].values == ref).all()
        r1 = np.exp(L9[:, 0] - logsumexp(L9, 1))
        old = pickle.load(open(P('out', 't14', f'sel_dense_{split}.pkl'), 'rb'))['C']
        old2 = pickle.load(open(P('out', 't19', f'sel_dense2_{split}.pkl'), 'rb'))['C']
        oldp = set((i, c) for o_ in (old, old2) for i, cs in o_.items() for c in cs)
        C = {}
        for i in np.where(scope & ((p1 < g.p1) | (q1 < g.p1) | (r1 < g.p1)))[0]:
            cs = list(dict.fromkeys([int(c) for c in I[i, :g.K]] + [int(c) for c in I8[i, :g.K]] + [int(c) for c in I9[i, :g.K]]))
            new = [c for c in cs if (int(i), c) not in oldp]
            if new: C[int(i)] = new
        pairs = sorted((i, c) for i, cs in C.items() for c in cs)
        print(split, f'images {len(C)} new pairs {len(pairs)} (old pairs {len(oldp)})', flush=True)
        if g.count: continue
        pickle.dump({'C': C, 'A': set()}, open(P('out', 't20', f'sel_dense3_{split}.pkl'), 'wb'))
        want = np.array(sorted({pos[i] * 2000 + c for i, c in pairs}), np.int64)
        JI, JC, JS = [], [], []; nfit = 0
        for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
            c0 = int(f[-7:-4]); off = int(np.where(ch == c0)[0].min()); z = np.load(f)
            key = (z['img'].astype(np.int64) + off) * 2000 + z['cls']; m = np.isin(key, want)
            if not m.any(): continue
            r = np.where(m)[0]; s = (z['ll'] + 1.2 * z['erase'] - VP[vk[z['S'][:, 0].astype(np.int64)]] - t7.penfun(z, o))[r]
            k2 = key[r] * 20000 + z['S'][r, 0].astype(np.int64)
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
                    if j == 0:   # +-90 region: sign-mirrored angle, and both +-88 for strongly rotated fits
                        ex = [-J[0, 2]] + ([88.0, -88.0] if abs(J[0, 2]) > 60 else [])
                        Jx = np.repeat(J[:1], len(ex), 0); Jx[:, 2] = ex; J = np.concatenate([J, Jx]); nj = len(J) - 1
                    JI.append(np.full(nj + 1, k // 2000)); JC.append(np.full(nj + 1, k % 2000)); JS.append(J.astype(np.float32))
        pr = np.array([(pos[i], c) for i, c in pairs], np.int32).reshape(-1, 2)
        out = dict(pairs=pr, js_img=np.concatenate(JI).astype(np.int32), js_cls=np.concatenate(JC).astype(np.int16), js_S=np.concatenate(JS),
                   ex_img=np.zeros(0, np.int32), ex_S=np.zeros((0, 6), np.float32))
        np.savez_compressed(P('kaggle', 'tgpu', 'ds', f'dense3_{split}.npz'), **out)
        print(split, f'pairs {len(pr)} (with a2gxd fits {nfit}) explicit starts {len(out["js_S"])} est fits {16 * len(pr) + len(out["js_S"])}', flush=True)
