"""tmpl5 diagnostics: held in-scope (pooled top-1 < .99, v3 truth conf > .99) errors of the tmpl4 recipe.
  python tmpl5_diag.py list   -> out/tmpl5/errs.npz (image, truth, tmpl4 top, s gap, truth fit params)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl4_eval import DIRS3
O5 = P('out', 'tmpl5'); os.makedirs(O5, exist_ok=True)

if __name__ == '__main__':
    d = pooled(); tl, tc = truth_held(d['hn'])
    Fd = feats('held', 0.9, dirs=(DIRS3, ('tmpl4', ('y',))), vpen=[0, 0, 2, 2])
    I, L = d['Ih'], d['Lh']; need = np.where(np.exp(L[:, 0]) < 0.99)[0]
    rows = []
    for im in need:
        if tc[im] <= 0.99: continue
        c, Fm = Fd[int(im)]; s = Fm[:, 0]
        r = rerank(L[im], I[im], c, 0.35 * np.maximum(s - s.max(), -8)); top = I[im][r.argmax()]
        t = tl[im]; it = np.where(c == t)[0]
        st = s[it[0]] if len(it) else np.nan; fb = Fm[s.argmax()]
        ft = Fm[it[0]] if len(it) else np.full(Fm.shape[1], np.nan)
        rows.append((im, t, top, c[s.argmax()], st - s.max(), int(top != t), *ft, *fb))
    R = np.array(rows, np.float64)
    np.save(os.path.join(O5, 'diag_rows.npy'), R)
    nf = len(FCOLS); err = R[:, 5] == 1
    print('in-scope', len(R), 'errors', err.sum(), 'template-top != truth', (R[:, 3] != R[:, 1]).sum())
    g = R[:, 4]
    print('truth not scored', np.isnan(g).sum(), 'among errors', np.isnan(g[err]).sum())
    tw = R[:, 3] != R[:, 1]
    for lo, hi in [(-1e9, -30), (-30, -10), (-10, -3), (-3, -0.001)]:
        m = tw & (g > lo) & (g <= hi); print(f'template prefers wrong by ({-hi:.0f},{-lo:.0f}] nats: {m.sum()}  (final errors {(m & err).sum()})')
    sig = R[:, 6 + 3]
    for a, b in [(0, 18), (18, 27), (27, 60)]:
        m = tw & (sig >= a) & (sig < b); print(f'truth-fit sigma [{a},{b}): template-wrong {m.sum()}, >10 nats {(m & (g < -10)).sum()}, final err {(m & err).sum()}')


def fit_pairs(X, pairs, cv, M, R=16, vpen=(0, 0, 2, 2), lam=0.9, **kw):
    """Best (over R coarse4 starts) refine3 fit for each (image idx into X, class): score, params dict, mu (n,32,32)."""
    import tmpl4_score as t4
    from tmpl3_score import refine3
    Xi, _ = t4.prep(X)
    rho, S = t4.coarse4(Xi, pairs, cv, M, R=R)
    ll, par, mu = refine3(X, pairs[:, 0].repeat(R), S.reshape(-1, 6), M, chunk=2048, erase=True, ret_mu=True, **kw)
    s = ll + lam * par['erase'] - np.asarray(vpen, np.float32)[vkind()[S.reshape(-1, 6)[:, 0].astype(int)]]
    s = s.reshape(len(pairs), R); b = s.argmax(1); j = np.arange(len(pairs)) * R + b
    P_ = {k: v[j] for k, v in par.items()}; P_['vid'] = S.reshape(-1, 6)[j, 0].astype(int); P_['fl'] = S.reshape(-1, 6)[j, 1]; P_['ll'] = ll[j]
    return s.max(1), P_, mu[j]


def montage(fn, X, cols, titles, z=3):
    """PIL montage. X (n,32,32); cols: list of (arr (n,32,32), 'img'|'res'); res in [-2,2] blue(-)/red(+). titles[-1]: row labels."""
    from PIL import Image, ImageDraw
    n = len(X); k = 1 + len(cols); W = 32 * z + 4; LH = 11; H = 32 * z + LH
    out = Image.new('RGB', (k * W, n * H + 12), (255, 255, 255)); dr = ImageDraw.Draw(out)
    for j, t in enumerate(['image'] + list(titles[:-1])): dr.text((j * W + 2, 0), t, fill=(0, 0, 0))
    def tile(a, kind):
        if kind == 'res':
            v = np.clip(a / 2, -1, 1); r = np.where(v > 0, 255, 255 * (1 + v)); b = np.where(v < 0, 255, 255 * (1 - v)); gch = 255 * (1 - np.abs(v))
            im = np.stack([r, gch, b], -1)
        else: im = np.repeat(np.clip(a, 0, 255)[..., None], 3, -1)
        return Image.fromarray(im.astype(np.uint8)).resize((32 * z, 32 * z), Image.NEAREST)
    for i in range(n):
        y = 12 + i * H; dr.text((2, y), titles[-1][i], fill=(0, 0, 0))
        out.paste(tile(X[i].astype(np.float32), 'img'), (0, y + LH))
        for j, (arr, kind) in enumerate(cols): out.paste(tile(arr[i], kind), ((j + 1) * W, y + LH))
    out.save(fn)


def smooth_res(X, mu, sig):
    from scipy.ndimage import uniform_filter
    r = (X.astype(np.float32) - mu) / sig[:, None, None]
    sp = (X == 25) | (X == 245); r[sp] = 0
    return np.stack([uniform_filter(a, 3) * 3 for a in r])   # ~unit variance under the model
