"""Corrected corruption generator for Pokewars (numpy), measured on labeled train images (scripts and data in out/gen/):
every image is drawn from one of THREE DIFFICULTY TIERS, and all corruption ranges are set by the tier.
Within a tier the parameters are independent (|Spearman| < 0.2 among sigma, contrast, blur, S&P, shift, shear, scale, angle).

  tier  share  rotation  shift(px)  scale       shear (mixture)     blur(px), skewed low    noise sigma  contrast  S&P (total)
  T1    0.15   +-30      +-4        0.70-1.08   8%:  U(+-.25)       0.40-0.60  (uniform)       10.5-17.5    117-166   0.1-1.1 %
  T2    0.35   +-60      +-6.5      0.69-1.24   18%: U(+-.15)       0.45-0.95  (lo+d*u^1.7)    17.5-27      89-147    0.5-1.9 %
  T3    0.50   +-90      +-7.8      0.74-1.29   22%: U(+-.30)       0.55-1.50  (lo+d*u^1.5)    26-37        71-129    1.2-2.8 %
  bg ~ U(185, 225) in every tier; fg = bg - contrast (contrast independent of bg). Salt = 245, pepper = 25, equal shares.
The old inferred model drew every parameter independently from the union ranges (rotation +-30 with a 10% tail to 60,
fg 50-130 independent of bg, sigma 13-37, ...): it never produced the +-90 deg rotations that ~1/3 of the hardest images have,
and it paired high noise with easy geometry/contrast. Random erasing (2.5-6.5 px rectangles filled with background): p 0.8, a second one with p 0.35 given the first
(old model: one, p 0.5); this was calibrated only coarsely, on low-noise T1 images.

gen(masks, vi, rng) -> uint8 (n,32,32), info dict.  masks: (V,S,S) float 0..1 bbox-square silhouettes (e.g. the 96-px
sprite masks / 255); the template spans the full 32-px frame at scale 1 (same convention as tmpl_score / synth_t).
synth_tier_t(...) is the same model in torch for the GPU kernels (drop-in for synth_t)."""
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter

TIERS = [
    dict(p=0.15, deg=30, trans=4.0, scale=(0.70, 1.08), aniso=0.07, p_shear=0.08, shear=0.25, blur=(0.40, 0.60), blur_pow=1.0,
         sigma=(10.5, 17.5), con=(117, 166), sp=(0.001, 0.011)),
    dict(p=0.35, deg=60, trans=6.5, scale=(0.69, 1.24), aniso=0.08, p_shear=0.18, shear=0.15, blur=(0.45, 0.95), blur_pow=1.7,
         sigma=(17.5, 27.0), con=(89, 147), sp=(0.005, 0.019)),
    dict(p=0.50, deg=90, trans=7.8, scale=(0.74, 1.29), aniso=0.09, p_shear=0.22, shear=0.30, blur=(0.55, 1.50), blur_pow=1.5,
         sigma=(26.0, 37.0), con=(71, 129), sp=(0.012, 0.028)),
]
COMMON = dict(bg=(185, 225), erase_p=0.8, erase_p2=0.35, erase_hw=(2.5, 6.5))


def _theta(fl, ang, s, an, sh, tx, ty):
    """Inverse affine (output normalized coords -> template normalized coords), forward A = R @ Shear @ diag(s*an*fl, s/an)."""
    c, sn = np.cos(ang), np.sin(ang); sx, sy = s * an * fl, s / an
    a11 = c * sx; a12 = c * sh * sy - sn * sy; a21 = sn * sx; a22 = sn * sh * sy + c * sy
    det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
    tnx, tny = tx * 2 / 32, ty * 2 / 32
    return np.stack([np.stack([i11, i12, -(i11 * tnx + i12 * tny)], -1), np.stack([i21, i22, -(i21 * tnx + i22 * tny)], -1)], -2)


def warp(mask, th, out=32):
    """Bilinear warp equal to torch grid_sample(align_corners=False, zeros padding)."""
    S = mask.shape[0]; g = (2 * np.arange(out) + 1) / out - 1
    xn, yn = np.meshgrid(g, g)                                          # output normalized x (cols), y (rows)
    xi = th[0, 0] * xn + th[0, 1] * yn + th[0, 2]; yi = th[1, 0] * xn + th[1, 1] * yn + th[1, 2]
    u = ((xi + 1) * S - 1) / 2; v = ((yi + 1) * S - 1) / 2
    return map_coordinates(mask, [v, u], order=1, mode='grid-constant', cval=0.0)


def sample_params(n, rng, tiers=TIERS, common=COMMON, tier=None):
    T = np.full(n, tier) if tier is not None else rng.choice(len(tiers), n, p=np.array([t['p'] for t in tiers]) / sum(t['p'] for t in tiers))
    U = lambda lo, hi: rng.uniform(lo, hi)
    P = {k: np.zeros(n) for k in ['fl', 'ang', 'scale', 'aniso', 'shear', 'tx', 'ty', 'blur', 'sigma', 'bg', 'fg', 'sp']}
    for i, t in enumerate(T):
        d = tiers[t]
        P['fl'][i] = -1.0 if rng.random() < 0.5 else 1.0
        P['ang'][i] = U(-d['deg'], d['deg']); P['scale'][i] = U(*d['scale']); P['aniso'][i] = np.exp(U(-d['aniso'], d['aniso']))
        P['shear'][i] = U(-d['shear'], d['shear']) if rng.random() < d['p_shear'] else 0.0; P['tx'][i] = U(-d['trans'], d['trans']); P['ty'][i] = U(-d['trans'], d['trans'])
        P['blur'][i] = d['blur'][0] + (d['blur'][1] - d['blur'][0]) * rng.random() ** d['blur_pow']; P['sigma'][i] = U(*d['sigma']); P['bg'][i] = U(*common['bg'])
        P['fg'][i] = P['bg'][i] - U(*d['con']); P['sp'][i] = U(*d['sp'])
    P['tier'] = T
    return P


def gen(masks, vi, rng, tiers=TIERS, common=COMMON, tier=None, P=None):
    """masks (V,S,S) float 0..1, vi (n,) variant ids. Returns uint8 images (n,32,32) and the parameter dict."""
    n = len(vi); P = P or sample_params(n, rng, tiers, common, tier)
    th = _theta(P['fl'], np.deg2rad(P['ang']), P['scale'], P['aniso'], P['shear'], P['tx'], P['ty'])
    m = np.stack([warp(masks[v], th[i]) for i, v in enumerate(vi)])
    # random erasing (rectangle, partial-pixel coverage) applied to the silhouette -> filled with background
    g1 = np.arange(32); hit = rng.random(n) < common['erase_p']
    cov = lambda c, l: np.clip(np.minimum(g1[None] + 1, (c + l / 2)[:, None]) - np.maximum(g1[None], (c - l / 2)[:, None]), 0, 1)
    for on in (hit, hit & (rng.random(n) < common.get('erase_p2', 0))):      # 1st erasure, optional 2nd
        cy, cx = rng.uniform(4, 28, n), rng.uniform(4, 28, n); h, w = rng.uniform(*common['erase_hw'], n), rng.uniform(*common['erase_hw'], n)
        E = cov(cy, h)[:, :, None] * cov(cx, w)[:, None, :] * on[:, None, None]; m = m * (1 - E)
    m = np.stack([gaussian_filter(a, b, mode='nearest', truncate=3.0) for a, b in zip(m, P['blur'])])
    im = P['bg'][:, None, None] + (P['fg'] - P['bg'])[:, None, None] * m + rng.normal(size=m.shape) * P['sigma'][:, None, None]
    im = np.clip(np.round(im), 0, 255)
    u = rng.random(m.shape) < P['sp'][:, None, None]; salt = rng.random(m.shape) < 0.5
    im[u & salt] = 245; im[u & ~salt] = 25
    P['erased'] = hit
    return im.astype(np.uint8), P


def synth_tier_t(masks, vi, gen_t=None, tiers=TIERS, common=COMMON):
    """Torch (GPU) version for the CNN kernels: masks (V,1,S,S) float tensor 0..1, vi (B,) long. Returns float (B,1,32,32) 0..255."""
    import math, torch, torch.nn.functional as F
    dev = masks.device; B = len(vi)
    R = lambda *s: torch.rand(*(s or (B,)), device=dev, generator=gen_t)
    pr = torch.tensor([t['p'] for t in tiers], device=dev); T = torch.multinomial(pr / pr.sum(), B, replacement=True, generator=gen_t)
    tab = lambda key, j=None: torch.tensor([(t[key] if j is None else t[key][j]) for t in tiers], device=dev, dtype=torch.float32)[T]
    Ut = lambda key: tab(key, 0) + (tab(key, 1) - tab(key, 0)) * R()
    Us = lambda key: (2 * R() - 1) * tab(key)
    fl = torch.where(R() < .5, -1., 1.); ang = Us('deg') * math.pi / 180; s = Ut('scale'); an = torch.exp(Us('aniso')); sh = Us('shear') * (R() < tab('p_shear')).float()
    tx = Us('trans') * 2 / 32; ty = Us('trans') * 2 / 32
    c, sn = torch.cos(ang), torch.sin(ang); sx, sy = s * an * fl, s / an
    a11 = c * sx; a12 = c * sh * sy - sn * sy; a21 = sn * sx; a22 = sn * sh * sy + c * sy
    det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
    th = torch.stack([torch.stack([i11, i12, -(i11 * tx + i12 * ty)], 1), torch.stack([i21, i22, -(i21 * tx + i22 * ty)], 1)], 1)
    m = F.grid_sample(masks[vi].float(), F.affine_grid(th, (B, 1, 32, 32), align_corners=False), align_corners=False)
    gi = torch.arange(32, device=dev).float(); lo, hi = common['erase_hw']
    cov = lambda cc, l: (torch.minimum(gi[None] + 1, (cc + l / 2)[:, None]) - torch.maximum(gi[None], (cc - l / 2)[:, None])).clamp(0, 1)
    hit = (R() < common['erase_p']).float()
    for on in (hit, hit * (R() < common.get('erase_p2', 0)).float()):
        cy, cx = 4 + 24 * R(), 4 + 24 * R(); h, w = lo + (hi - lo) * R(), lo + (hi - lo) * R()
        E = cov(cy, h)[:, :, None] * cov(cx, w)[:, None, :] * on[:, None, None]
        m = m * (1 - E[:, None])
    bs = tab('blur', 0) + (tab('blur', 1) - tab('blur', 0)) * R() ** tab('blur_pow'); k = torch.arange(-5, 6, device=dev).float()
    k1 = torch.exp(-k[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
    m = F.conv2d(F.pad(m.view(1, B, 32, 32), (5,) * 4, mode='replicate'), (k1[:, :, None] * k1[:, None, :])[:, None], groups=B).view(B, 1, 32, 32)
    bg = common['bg'][0] + (common['bg'][1] - common['bg'][0]) * R(); fg = bg - Ut('con')
    x = bg[:, None, None, None] + (fg - bg)[:, None, None, None] * m + torch.randn(m.shape, device=dev, generator=gen_t) * Ut('sigma')[:, None, None, None]
    x = x.round().clamp(0, 255)
    u = torch.rand(m.shape, device=dev, generator=gen_t) < Ut('sp')[:, None, None, None]; salt = torch.rand(m.shape, device=dev, generator=gen_t) < .5
    return torch.where(u, torch.where(salt, torch.full_like(x, 245.), torch.full_like(x, 25.)), x)
