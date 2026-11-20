"""Brute-force pose search (flip x angle x scale x shift) of given (image, variant) pairs: max Pearson correlation of the
blurred bilinear template render with the image (S&P / clipped excluded). Used to tell search failures from silhouette mismatches.
  python tmpl8_gsearch.py <idx list from survey_11> """
import os, sys, json, math, numpy as np, torch, torch.nn.functional as F
torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); A = os.path.join(ROOT, 'out', 'provenance', 'assets')


def search(x, mask, angs=np.arange(-180, 180, 5.0), scales=np.exp(np.linspace(np.log(0.65), np.log(1.4), 9)), blur=0.6, sh=9):
    x = torch.tensor(x, dtype=torch.float32); ok = ~((x == 25) | (x == 245) | (x == 0) | (x == 255))
    mk = torch.tensor(mask, dtype=torch.float32)[None, None]
    P = [(fl, a, s) for fl in (1.0, -1.0) for a in angs for s in scales]; th = []
    for fl, a, s in P:
        r = math.radians(a); A_ = np.array([[math.cos(r), -math.sin(r)], [math.sin(r), math.cos(r)]]) @ np.diag([s * fl, s])
        th.append(np.c_[np.linalg.inv(A_) * (48 / 32), np.zeros(2)])
    th = torch.tensor(np.array(th), dtype=torch.float32)
    k = torch.arange(-3, 4).float(); g = torch.exp(-k ** 2 / (2 * blur ** 2)); g = g / g.sum()
    best = (-2, None)
    for c0 in range(0, len(P), 128):
        t = th[c0:c0 + 128]; m = F.grid_sample(mk.expand(len(t), 1, -1, -1), F.affine_grid(t, (len(t), 1, 48, 48), align_corners=False), align_corners=False)
        m = F.conv2d(F.conv2d(m, g.view(1, 1, 1, 7), padding=(0, 3)), g.view(1, 1, 7, 1), padding=(3, 0))[:, 0]   # (b,48,48) canvas
        w = m.unfold(1, 32, 1).unfold(2, 32, 1)    # (b, 17, 17, 32, 32) windows = shifts
        o = ok.float(); n = o.sum(); xv = (x * o); mx = xv.sum() / n; xc = (x - mx) * o
        wm = (w * o).sum((-1, -2)) / n; cov = (w * xc).sum((-1, -2)); vw = (w * w * o).sum((-1, -2)) / n - wm ** 2
        r = cov / n / torch.sqrt(vw.clamp_min(1e-6) * (xc ** 2).sum() / n)
        r = -r   # silhouette is dark
        v, i = r.view(-1).max(0)
        if v > best[0]: best = (float(v), (P[c0 + int(i) // (17 * 17)], int(i) % (17 * 17)))
    return best


if __name__ == '__main__':
    s = np.load(os.path.join(ROOT, 'out', 'gen', 'survey_11.npz')); meta = json.load(open(os.path.join(A, 'variants_meta.json')))['meta']
    M = np.load(os.path.join(A, 'masks.npz'))['masks'].astype(np.float32) / 255
    spv = json.load(open(os.path.join(A, 'species_variants.json')))
    for i in map(int, sys.argv[1:]):
        v0 = int(s['S'][i, 0]); sp = meta[v0]['species_id']
        res = [(meta[v]['kind'], round(search(s['X'][i], M[v])[0], 3)) for v in spv[str(sp)]]
        print(i, meta[v0]['identifier'], 'fit-kind', meta[v0]['kind'], res, flush=True)


def sil_file(f, S=96):
    from PIL import Image
    a = np.array(Image.open(f).convert('RGBA'))[..., 3].astype(np.float32) / 255
    ys, xs = np.where(a > 0.5); a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape; L = max(h, w); c = np.zeros((L, L), np.float32); c[(L - h) // 2:(L - h) // 2 + h, (L - w) // 2:(L - w) // 2 + w] = a
    return np.array(Image.fromarray(c, 'F').resize((S, S), Image.BOX if L > S else Image.BILINEAR))
