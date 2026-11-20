"""tmpl8: pixel-level forward-model comparison on the CLEANEST labeled train images (survey_11 truth fits, low sigma).
For each image the true variant/flip/pose from out/gen/survey_11.npz is refined (Nelder-Mead on pose + blur, intensity a + c*m
profiled by IRLS, Student-t(4) pixel loss with S&P/clipped pixels excluded) under several renderers:
  render kinds:  b96   bilinear from the 96-px LANCZOS mask (current model)
                 ss    4x4 supersampled (box-antialiased) bilinear from a 384-px hi-res alpha mask
                 n32   hi-res alpha area-resized to 32x32, then affine with NEAREST at 32 px
                 l32   ... bilinear at 32 px
                 pt    point-sampled hi-res alpha (no antialias)
  blur kinds:    g     full Gaussian (truncate 3)       k3/k5  Gaussian truncated to 3x3 / 5x5 (normalized)
Output: out/tmpl8/clean_<tag>.npz with per-image scores for every (render, blur) combo.
  python tmpl8_clean.py --n 120 --combos b96:g,ss:g,n32:g,l32:g,pt:g,b96:k3"""
import os, sys, json, argparse, time
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import numpy as np
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter, correlate1d, uniform_filter
from scipy.optimize import minimize
from scipy.special import gammaln
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'out', 'provenance', 'assets'); SPR = os.path.join(ROOT, 'out', 'provenance', 'sprites_full')
O8 = os.path.join(ROOT, 'out', 'tmpl8'); os.makedirs(O8, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'src'))
from gen_model import _theta

HR = 384


def hires(vid, meta, thr=0.5, size=HR, path=None):
    m = meta[vid]; f = path or os.path.join(SPR, f"{m['kind']}_{m['pokemon_id']}.png")
    a = np.array(Image.open(f).convert('RGBA'))[..., 3].astype(np.float32) / 255
    ys, xs = np.where(a > thr); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape; L = max(h, w); c = np.zeros((L, L), np.float32); c[(L - h) // 2:(L - h) // 2 + h, (L - w) // 2:(L - w) // 2 + w] = a
    return np.array(Image.fromarray(c, 'F').resize((size, size), Image.BOX if L > size else Image.BILINEAR))


def area_resize(m, out=32):
    return np.array(Image.fromarray(m.astype(np.float32), 'F').resize((out, out), Image.BOX))


def coords(th, out=32, ss=1):
    g = (2 * (np.arange(out * ss) + 0.5) / (out * ss)) - 1
    xn, yn = np.meshgrid(g, g)
    xi = th[0, 0] * xn + th[0, 1] * yn + th[0, 2]; yi = th[1, 0] * xn + th[1, 1] * yn + th[1, 2]
    return xi, yi


def sample(mask, xi, yi, order):
    S = mask.shape[0]; u = ((xi + 1) * S - 1) / 2; v = ((yi + 1) * S - 1) / 2
    if order == 0: u, v = np.round(u), np.round(v)
    return map_coordinates(mask, [v, u], order=min(order, 1) if order < 3 else 3, mode='grid-constant', cval=0.0, prefilter=False)


def render(kind, R, th):
    if kind == 'b96': return sample(R['m96'], *coords(th), 1)
    if kind == 'ss':
        xi, yi = coords(th, ss=4); return sample(R['hr'], xi, yi, 1).reshape(32, 4, 32, 4).mean((1, 3))
    if kind.startswith('ss') and kind != 'ss':
        k = kind[2:]; src = R['m96'] if k == '96' else R['hr']; q = 4 if k == '96' else int(k)
        xi, yi = coords(th, ss=q); return sample(src, xi, yi, 1).reshape(32, q, 32, q).mean((1, 3))
    if kind == 'l64':
        xi, yi = coords(th, out=64); return sample(R['m64'], xi, yi, 1).reshape(32, 2, 32, 2).mean((1, 3))
    if kind in ('q2', 'pq2'):
        src = R['m96'] if kind == 'q2' else R['pf96']; xi, yi = coords(th, ss=2); return sample(src, xi, yi, 1).reshape(32, 2, 32, 2).mean((1, 3))
    if kind == 'pf96': return sample(R['pf96'], *coords(th), 1)
    if kind == 'pf96g': return sample(R['pf96g'], *coords(th), 1)
    if kind == 'pt': return sample(R['hr'], *coords(th), 1)
    if kind == 'n32': return sample(R['m32'], *coords(th), 0)
    if kind == 'l32': return sample(R['m32'], *coords(th), 1)
    if kind == 'c32': return np.clip(sample(R['m32'], *coords(th), 3), 0, 1)
    raise ValueError(kind)


def blur(m, b, kind):
    b = max(b, 0.05)
    if kind == 'g': return gaussian_filter(m, b, mode='nearest', truncate=3.0)
    r = {'k3': 1, 'k5': 2, 'k7': 3}[kind]; k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * b * b)); k /= k.sum()
    return correlate1d(correlate1d(m, k, 0, mode='nearest'), k, 1, mode='nearest')


NU = 4.0


def tll(r, s):
    z2 = (r / s) ** 2
    return gammaln((NU + 1) / 2) - gammaln(NU / 2) - 0.5 * np.log(NU * np.pi) - np.log(s) - (NU + 1) / 2 * np.log1p(z2 / NU)


def profile(x, m, ok, sig, a0, c0):
    a, c = a0, c0
    for _ in range(3):
        r = x - a - c * m; w = (NU + 1) / (NU + (r / sig) ** 2) * ok
        W = w.sum(); Sm = (w * m).sum(); Smm = (w * m * m).sum(); Sx = (w * x).sum(); Smx = (w * m * x).sum()
        det = W * Smm - Sm * Sm
        if det < 1e-6: break
        a = (Smm * Sx - Sm * Smx) / det; c = (W * Smx - Sm * Sx) / det
    return a, c


def fit_one(x, R, p0, fl, sig, a0, c0, rk, bk, maxfev=1500):
    xf = x.astype(np.float64); ok = ~np.isin(x, [0, 25, 245, 255])
    st = {}

    def f(p):
        ang, ls, lan, sh, tx, ty, bl = p
        th = _theta(np.array([fl]), np.array([np.deg2rad(ang)]), np.array([np.exp(ls)]), np.array([np.exp(lan)]), np.array([sh]),
                    np.array([tx]), np.array([ty]))[0]
        m = blur(render(rk, R, th), abs(bl), bk)
        a, c = profile(xf, m, ok, sig, a0, c0)
        v = -(tll(xf - a - c * m, sig) * ok).sum() + 0.5 * (lan / 0.1) ** 2
        st['last'] = (m, a, c); return v
    best = None
    for it in range(2):
        init = p0 if best is None else best.x
        steps = np.array([3.0, 0.03, 0.03, 0.05, 0.4, 0.4, 0.1]) / (it + 1)
        sim = np.r_[[init], init + np.diag(steps)]
        r = minimize(f, init, method='Nelder-Mead', options=dict(initial_simplex=sim, maxfev=maxfev, xatol=1e-3, fatol=1e-3))
        if best is None or r.fun < best.fun: best = r
    f(best.x); m, a, c = st['last']
    return best.fun, best.x, m, a, c


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=120); ap.add_argument('--combos', default='b96:g,ss:g,n32:g,l32:g,pt:g')
    ap.add_argument('--tag', default='a'); ap.add_argument('--sigmax', type=float, default=15.0); ap.add_argument('--off', type=int, default=0)
    g = ap.parse_args()
    meta = json.load(open(os.path.join(A, 'variants_meta.json')))['meta']; M96 = np.load(os.path.join(A, 'masks.npz'))['masks']
    d = np.load(os.path.join(ROOT, 'out', 'gen', 'survey_11.npz'))
    sel = np.where(d['p_sig'] < g.sigmax)[0]; sel = sel[np.argsort(d['p_sig'][sel])][g.off:g.off + g.n]
    combos = [c.split(':') for c in g.combos.split(',')]
    out = {f'{r}:{b}': np.zeros(len(sel)) for r, b in combos}; PAR = {k: np.zeros((len(sel), 7)) for k in out}
    MU = {k: np.zeros((len(sel), 32, 32), np.float32) for k in out}
    t0 = time.time()
    for i, j in enumerate(sel):
        vid, fl = int(d['S'][j, 0]), float(d['S'][j, 1])
        hr = hires(vid, meta); R = dict(m96=M96[vid].astype(np.float32) / 255, hr=hr, m32=area_resize(hr), m64=area_resize(hr, 64)); R['pf96'] = uniform_filter(R['m96'], 3, mode='constant'); R['pf96g'] = gaussian_filter(R['m96'], 0.87, mode='constant')
        p0 = np.array([d['p_ang'][j], np.log(d['p_scale'][j]), np.log(d['p_aniso'][j]), d['p_shear'][j], d['p_tx'][j], d['p_ty'][j], d['p_blur'][j]])
        sig = float(d['p_sig'][j]); a0 = float(d['p_bg'][j]); c0 = float(d['p_fg'][j] - d['p_bg'][j])
        for rk, bk in combos:
            k = f'{rk}:{bk}'; v, p, m, a, c = fit_one(d['X'][j], R, p0, fl, sig, a0, c0, rk, bk)
            out[k][i] = -v; PAR[k][i] = p; MU[k][i] = a + c * m
        if i % 10 == 9: print(i + 1, f'{time.time() - t0:.0f}s', {k: round(float(np.mean(out[k][:i + 1] - out[combos[0][0] + ':' + combos[0][1]][:i + 1])), 2) for k in out}, flush=True)
    np.savez(os.path.join(O8, f'clean_{g.tag}.npz'), sel=sel, X=d['X'][sel], **{'s_' + k: v for k, v in out.items()},
             **{'p_' + k: v for k, v in PAR.items()}, **{'mu_' + k: v for k, v in MU.items()})
    base = out[combos[0][0] + ':' + combos[0][1]]
    for k, v in out.items():
        dd = v - base; print(f'{k:8s} mean ll {v.mean():9.2f}  diff vs base {dd.mean():+7.2f} (se {dd.std() / np.sqrt(len(dd)):.2f})  win {np.mean(dd > 0):.2f}  blur med {np.median(np.abs(PAR[k][:, 6])):.3f}')
