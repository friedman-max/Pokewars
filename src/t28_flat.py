"""t28: zero-information specialist baseline: rescale the within-pair split logit of images whose top-2 is {a,b}
(held and test), new logit = w * (La - Lb) + c, mass of the pair kept. Also within-pair log loss / acc on held.
  python -I t28_flat.py a b [a b ...]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t28_common import base, score, fmt
from tgap_lib import lognorm


def resplit(I, L, a, b, fn):
    """fn(logit a-b, rows) -> new logit; applied where top-2 == {a,b} (either order)."""
    L = L.copy(); t2 = np.sort(I[:, :2], 1); m = np.where((t2[:, 0] == min(a, b)) & (t2[:, 1] == max(a, b)))[0]
    if len(m) == 0: return L, m
    ia = np.where(I[m, 0] == a, 0, 1); ib = 1 - ia
    la, lb = L[m, ia], L[m, ib]; tot = np.logaddexp(la, lb); z = fn(la - lb, m)
    L[m, ia] = tot - np.logaddexp(0, -z); L[m, ib] = tot - np.logaddexp(0, z)
    # keep rank order consistent (top-1 first)
    sw = L[m, 1] > L[m, 0]; r = m[sw]
    L[r, 0], L[r, 1] = L[r, 1].copy(), L[r, 0].copy(); I[r, 0], I[r, 1] = I[r, 1].copy(), I[r, 0].copy()
    return L, m


if __name__ == '__main__':
    d = base(); ref = score(d); print('tmpl26', fmt(ref), flush=True)
    ar = [int(x) for x in sys.argv[1:]]
    for a, b in zip(ar[0::2], ar[1::2]):
        I = d['Ih']; L = lognorm(d['Lh']); t2 = np.sort(I[:, :2], 1)
        m = (t2[:, 0] == min(a, b)) & (t2[:, 1] == max(a, b)); mt = m & np.isin(d['tl'], [a, b]) & (d['tc'] > 0.99)
        ia = np.where(I[mt, 0] == a, 0, 1); z = L[mt, ia] - L[mt, 1 - ia]; ya = d['tl'][mt] == a
        ll = np.mean(np.logaddexp(0, -np.where(ya, z, -z)))
        tt = np.sort(d['It'][:, :2], 1); mtest = ((tt[:, 0] == min(a, b)) & (tt[:, 1] == max(a, b))).sum()
        print(f'pair {a}/{b}: held top2 {m.sum()} (truth in pair {mt.sum()}, truth=a {ya.sum()}), test top2 {mtest}; '
              f'within-pair acc {np.mean((z > 0) == ya):.3f} logloss {ll:.3f} |z| median {np.median(np.abs(z)):.2f}', flush=True)
        for w in (0.0, 0.25, 0.5, 0.75, 1.25):
            for c in (0.0,):
                Ih = d['Ih'].copy(); Lh, _ = resplit(Ih, L, a, b, lambda z, m: w * z + c)
                It = d['It'].copy(); Lt, _ = resplit(It, lognorm(d['Lt']), a, b, lambda z, m: w * z + c)
                print(f'  w {w} c {c}: {fmt(score(d, Ih, Lh, It, Lt), ref)}', flush=True)
