"""t17: per-candidate residual features at the fitted pose (a2gxd best row per (image, class), same choice as t15.fits).
Renders the candidate mask at its fitted pose (a2 renderer: q 1, no prefilter, Gaussian blur), solves fg / bg by least squares on
valid pixels, and measures where the image disagrees with the rendered mask (3x3-median-smoothed normalised image z = (x-bg)/(fg-bg)):
  extra  = sum over model-background pixels (m < 0.2) of clip(z - 0.5, 0, 1)   (dark mass the mask cannot explain; erasure cannot make it)
  miss   = sum over model-body pixels (m > 0.8) of clip(0.5 - z, 0, 1)          (missing body mass; may be erasure)
  missb  = miss outside the best single erasure-like box (largest-mass 2..9 px rectangle of missing body removed)
  bnd    = mean squared noise-unit residual on the boundary band (0.2 <= m <= 0.8)
  python -I t17_resid.py   -> out/t17/resid_{held,test}.pkl  (columns img, cls, extra, miss, missb, bnd, area)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '4')
import sys, glob, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from pipeline import P

OUT = P('out', 't17'); os.makedirs(OUT, exist_ok=True)


def best_rows(split, margin=10.0):
    """t15.fits row choice; returns DataFrame (img, cls, v, flip, ang, scale, tx, ty, shear, aniso, blur, sig)."""
    import t14_score as ts, tmpl7_eval as t7
    vpv = ts.vpen('old'); o = t7.parse_pen('as_=200'); R = []
    for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - vpv[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, o)
        deep = z['src'] >= 3; key = z['img'].astype(np.int64) * 2000 + z['cls']; uk, inv = np.unique(key, return_inverse=True); best = {}
        for msk, nm in ((~deep, 'b'), (deep, 'd')):
            sv = np.where(msk, s, -np.inf); od = np.lexsort((-sv, inv)); first = od[np.r_[True, inv[od][1:] != inv[od][:-1]]]
            best[nm] = (first, sv[first])
        row = np.where(best['d'][1] - best['b'][1] > margin, best['d'][0], best['b'][0])
        R.append(pd.DataFrame(dict(img=z['ix'][uk // 2000], cls=uk % 2000, v=z['S'][row, 0].astype(np.int64), flip=z['S'][row, 1],
                                   **{k: z[k][row] for k in ('ang', 'scale', 'tx', 'ty', 'shear', 'aniso', 'blur', 'sig')})))
    return pd.concat(R, ignore_index=True)


def render(M, df):
    b = len(df); g = lambda k: torch.tensor(df[k].values, dtype=torch.float32)
    mk = M[torch.tensor(df['v'].values)].float()[:, None] / 255
    ang = g('ang') * math.pi / 180; s = g('scale'); an = g('aniso'); shr = g('shear'); fl = g('flip')
    c, sn = torch.cos(ang), torch.sin(ang); sx, sy = s * an * fl, s / an
    a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
    det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
    tnx, tny = g('tx') * 2 / 32, g('ty') * 2 / 32
    th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
    m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32, 32), align_corners=False), align_corners=False)
    KR = 5; kk = torch.arange(-KR, KR + 1).float(); bs = g('blur').clamp(0.2, 1.8)
    k1 = torch.exp(-kk[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
    m = F.pad(m.view(1, b, 32, 32), (KR,) * 4, mode='replicate')
    m = F.conv2d(m, k1[:, None, None, :], groups=b); m = F.conv2d(m, k1[:, None, :, None], groups=b)
    return m.view(b, 32, 32)


def med3(z, valid):
    zp = F.pad(torch.where(valid, z, torch.nan)[:, None], (1, 1, 1, 1), value=float('nan'))
    u = F.unfold(zp, 3).view(len(z), 9, 32, 32); return torch.nan_to_num(torch.nanmedian(u, 1).values, nan=0.0)


def box_max(a):
    """largest sum of `a` (n,32,32) over axis-aligned boxes with sides 2..9 (erasure-like)."""
    best = torch.zeros(len(a)); cs = F.pad(a.cumsum(1).cumsum(2), (1, 0, 1, 0))
    for h in range(2, 10):
        for w in range(2, 10):
            sm = cs[:, h:, w:] - cs[:, :-h, w:] - cs[:, h:, :-w] + cs[:, :-h, :-w]; best = torch.maximum(best, sm.flatten(1).max(1).values)
    return best


def feats(split, X, chunk=4096):
    M = torch.tensor(np.load(P('out', 'tmpl9', 'assets', 'masks.npz'))['masks'], dtype=torch.uint8)
    B = best_rows(split); print(split, 'rows', len(B), flush=True); out = []
    xs = torch.tensor(X.astype(np.float32))
    for a in range(0, len(B), chunk):
        df = B.iloc[a:a + chunk]; m = render(M, df); x = xs[torch.tensor(df['img'].values)]
        valid = ~((x == 25) | (x == 245)); vf = valid.float()
        # least squares x = bg + (fg - bg) m on valid pixels
        n = vf.sum((1, 2)); sm = (m * vf).sum((1, 2)); smm = (m * m * vf).sum((1, 2)); sx = (x * vf).sum((1, 2)); smx = (m * x * vf).sum((1, 2))
        det = n * smm - sm * sm; dlt = (n * smx - sm * sx) / det.clamp(min=1e-6); bg = (sx - dlt * sm) / n
        dlt = torch.where(dlt > -20, torch.full_like(dlt, -20.0), dlt)   # fg darker than bg by >= 20
        z = (x - bg[:, None, None]) / dlt[:, None, None]; zs = med3(z, valid)
        sig = torch.tensor(df['sig'].values, dtype=torch.float32).clamp(min=5)
        r = (x - bg[:, None, None] - dlt[:, None, None] * m) / sig[:, None, None]
        ob = (m < 0.2).float(); ib = (m > 0.8).float(); bd = ((m >= 0.2) & (m <= 0.8)).float() * vf
        mi = (0.5 - zs).clamp(0, 1) * ib
        f = dict(img=df['img'].values, cls=df['cls'].values, extra=((zs - 0.5).clamp(0, 1) * ob).sum((1, 2)).numpy(),
                 miss=mi.sum((1, 2)).numpy(), area=(m.sum((1, 2))).numpy(),
                 bnd=((r * r * bd).sum((1, 2)) / bd.sum((1, 2)).clamp(min=1)).numpy())
        f['missb'] = f['miss'] - box_max(mi).numpy(); out.append(pd.DataFrame(f))
        if a % (chunk * 20) == 0: print(split, a, flush=True)
    R = pd.concat(out, ignore_index=True); R.to_pickle(os.path.join(OUT, f'resid_{split}.pkl')); print(split, 'done', R.describe().T[['mean', '50%']], flush=True)


if __name__ == '__main__':
    from tmpl_lib import images
    torch.set_num_threads(4)
    z = np.load(P('out', 't13', 'cache_tmpl14.npz'), allow_pickle=True)
    hn = z['hn']; tn = pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values
    for split, names, src in (('held', hn, 'train'), ('test', tn, 'test')):
        if len(sys.argv) > 1 and split not in sys.argv[1:]: continue
        feats(split, images(names, src))
    print('RESID_DONE')
