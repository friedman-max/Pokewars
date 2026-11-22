"""t14: confusable-set selection on the tmpl12 pooled posterior (out/t13/cache_tmpl12.npz).
C(image) = {top1} + {c in top-K: p_c >= pmin and centred-mask IoU(c, top1) >= u0}; kept if |C| >= 2 and the image is in the
template scope (kaggle/tgpu/ds/<split>.npz).  sel(split, ...) -> dict image(pooled idx) -> list of classes."""
import os, sys, pickle
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.special import logsumexp
from pipeline import P
import tmpl12_cal as tc

IOUF = P('out', 't14', 'iou.pkl')


def load_iou():
    if os.path.exists(IOUF): tc.IOU.update(pickle.load(open(IOUF, 'rb')))


def save_iou(): pickle.dump(tc.IOU, open(IOUF, 'wb'))


def sel(I, L, scope, K=5, pmin=0.01, u0=0.85):
    load_iou(); out = {}
    p = np.exp(L - logsumexp(L, 1, keepdims=True))
    for i in np.where(scope & (p[:, 1] >= pmin))[0]:
        t = int(I[i, 0]); C = [t]
        for j in range(1, K):
            if p[i, j] >= pmin and tc.iou(int(I[i, j]), t) >= u0: C.append(int(I[i, j]))
        if len(C) >= 2: out[int(i)] = C
    save_iou(); return out


if __name__ == '__main__':
    from t13_erran import load
    d = load(['tmpl12']); tl, tcf = d['tl'], d['tc']
    ds = np.load(P('kaggle', 'tgpu', 'ds', 'held.npz')); scope = np.zeros(len(tl), bool); scope[ds['ix']] = True
    wrong = (d['Ih'][:, 0] != tl) & (tcf > 0.99)
    for u0 in (0.8, 0.85, 0.9):
        for pmin in (0.003, 0.01, 0.03):
            S = sel(d['Ih'], d['Lh'], scope, 5, pmin, u0)
            cov = sum(1 for i in np.where(wrong)[0] if i in S and tl[i] in S[i])
            print(f'u0 {u0} pmin {pmin}: held imgs {len(S)} pairs {sum(map(len, S.values()))} wrong covered {cov}/{wrong.sum()}', flush=True)
