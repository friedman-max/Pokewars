"""t18: calibrated pose prior from the labeled wide-box truth fits (out/t18/labfit_a2_*.npz, src/t18_labfit.py) and prior-adjusted
template scores for every a2gxd candidate fit (and the held t14 dense refit).
Prior: independent 1-D KDE log densities (bandwidth Scott x 1.5, 2% broad floor) of |ang|, log scale, blur, tx, ty, log aniso, shear;
logprior(row) = sum of the terms minus its value at the mode (<= ~0; constants cancel across candidates of one image).
Per (image, class): best a2gxd row under s + w * logprior (s = t15.fits score incl. the deep/basic margin rule), w in WS.
  python -I t18_prior.py   -> out/t18/prior_{held,test}.pkl  (img = pooled index, cls, fin_w<w>, lpp_w<w>), out/t18/prior_dense_held.pkl"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '4')
import sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.stats import gaussian_kde
from pipeline import P

WS = (0.5, 1.0)
KEYS = ('aang', 'lsc', 'blur', 'tx', 'ty', 'lan', 'shear')


def tr(z):
    return dict(aang=np.abs(z['ang']), lsc=np.log(z['scale']), blur=z['blur'], tx=z['tx'], ty=z['ty'], lan=np.log(z['aniso']), shear=z['shear'])


class Prior:
    def __init__(self, floor=0.02, bwm=1.5):
        Z = [np.load(f) for f in sorted(glob.glob(P('out', 't18', 'labfit_a2_[0-9].npz')))]
        z = {k: np.concatenate([q[k] for q in Z]) for k in Z[0].files}; t = tr(z); self.f = {}
        for k in KEYS:
            v = t[k].astype(np.float64)
            if k == 'aang': v = np.r_[v, -v]                    # reflect at 0
            kd = gaussian_kde(v); kd.set_bandwidth(kd.factor * bwm)
            lo, hi = np.percentile(v, 0.1), np.percentile(v, 99.9); w = hi - lo; g = np.linspace(lo - w, hi + w, 2001)
            d = kd(g) * (2 if k == 'aang' else 1); d = (1 - floor) * d + floor / (3 * w)
            ld = np.log(d); self.f[k] = (g, ld - ld.max())
        self.z = z

    def __call__(self, z):
        t = tr(z); out = 0.0
        for k in KEYS:
            g, ld = self.f[k]; out = out + np.interp(t[k], g, ld)
        return out


def best(files, pr, deep_rule=True, margin=10.0):
    import t14_score as ts, tmpl7_eval as t7
    vpv = ts.vpen('old'); o = t7.parse_pen('as_=200'); R = []
    for f in files:
        z = np.load(f); s0 = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o); lp = pr(z)
        key = z['img'].astype(np.int64) * 2000 + z['cls']; uk, inv = np.unique(key, return_inverse=True)
        D = dict(img=z['ix'][uk // 2000], cls=uk % 2000)
        for w in (0.0,) + WS:
            s = s0 + w * lp
            if deep_rule and 'src' in z.files:
                deep = z['src'] >= 3; bb = {}
                for msk, nm in ((~deep, 'b'), (deep, 'd')):
                    sv = np.where(msk, s, -np.inf); od = np.lexsort((-sv, inv)); first = od[np.r_[True, inv[od][1:] != inv[od][:-1]]]
                    bb[nm] = (first, sv[first])
                g = bb['d'][1] - bb['b'][1]; row = np.where(g > margin, bb['d'][0], bb['b'][0]); fin = bb['b'][1] + np.maximum(g - margin, 0)
            else:
                od = np.lexsort((-s, inv)); row = od[np.r_[True, inv[od][1:] != inv[od][:-1]]]; fin = s[row]
            D[f'fin_w{w:g}'] = fin; D[f'lpp_w{w:g}'] = lp[row]
        R.append(pd.DataFrame(D))
    return pd.concat(R, ignore_index=True)


if __name__ == '__main__':
    pr = Prior()
    for k in KEYS:
        g, ld = pr.f[k]; q = np.percentile(tr(pr.z)[k], [1, 5, 50, 95, 99])
        print(k, 'logprior at labeled q1/5/50/95/99:', np.interp(q, g, ld).round(2), 'q', q.round(3))
    lpl = pr(pr.z); print('labeled total logprior q', np.percentile(lpl, [1, 5, 50, 95]).round(2))
    if len(sys.argv) > 1 and sys.argv[1] == 'dense':   # dense refits only (after the Kaggle test dense job is imported)
        for split in ('held', 'test'):
            fd = sorted(glob.glob(P('out', 'tgpu', 't14_dense', f'{split}_[0-9][0-9][0-9].npz')))
            if fd: B = best(fd, pr, deep_rule=False); B.to_pickle(P('out', 't18', f'prior_dense_{split}.pkl')); print('dense', split, len(B))
        sys.exit(0)
    for split in ('held', 'test'):
        B = best(sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))), pr)
        B.to_pickle(P('out', 't18', f'prior_{split}.pkl')); print(split, len(B), B.describe().T[['mean', '50%']].round(2), flush=True)
    fd = sorted(glob.glob(P('out', 'tgpu', 't14_dense', 'held_[0-9][0-9][0-9].npz')))
    if fd: B = best(fd, pr, deep_rule=False); B.to_pickle(P('out', 't18', 'prior_dense_held.pkl')); print('dense held', len(B))
    print('PRIOR_DONE')
