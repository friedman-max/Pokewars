#!/usr/bin/env python3
"""Pokewars Colab/standalone trainer, derived from kaggle/cnn7a/kernel.py (same model, tier generator, +-90 rotation aug,
val-selected TTA and the same output files), without Kaggle paths and with:
  * CLI args (--data/--out/--seed/--arch/--width/--budget_h/--batch/--amp/...),
  * GPU auto-detection: bf16 autocast on Ampere+ (A100/L4), fp16+GradScaler on T4/V100, TF32 matmuls,
  * optional torch.compile (--compile),
  * checkpoints every --ckpt_min minutes to --out/ckpt.pt; --resume continues a preempted run (the wall-clock budget
    counts only time up to the last checkpoint, so time lost to a preemption is not charged),
  * --smoke: tiny CPU end-to-end run on a class subset (same as cnn7a SMOKE=1).

--data DIR is either the unpacked bundle from colab/make_bundle.sh (flat: train.csv test.csv {train,test}_u8.npy
{train,test}_names.txt pseudo_labels.csv masks.npz variants.json form_mix.json) or the repo root (data/, data/images/,
kaggle/pseudo_ds3/, kaggle/sprite_masks_ds/).

Outputs in --out (identical format to the Kaggle kernels): test_top32.npz, unl_top32.npz (idx int16 / logp float16, top 32),
test_names.csv, unl_names.csv, val_logp.npy (float16), val_y.npy, plus net.pt (selected weights), run.json and train.log.

Example: python colab/train.py --data /content/data --out /content/drive/MyDrive/pokewars/runs/colab1 --seed 1 --budget_h 3
"""
import os, sys, json, time, math, copy, argparse, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

AUG = 'noise'     # set from args in main()
P_ROT = 0.4
AMP_DTYPE = None  # torch.bfloat16 / torch.float16 / None
def bn(c): return nn.BatchNorm2d(c)


# ---------------- cnn2a/cnn3a ResNet18 (kept for comparison / fallback) ----------------
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = bn(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = bn(o)
        s.sh = nn.Sequential() if st == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), bn(o))
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sh(x))


class R18(nn.Module):
    def __init__(s, w=64, nb=(2, 2, 2, 2), nc=1025):
        super().__init__(); s.stem = nn.Sequential(nn.Conv2d(1, w, 3, 1, 1, bias=False), bn(w), nn.ReLU())
        L = []; i = w
        for k, n in enumerate(nb):
            o = w * 2 ** k
            for j in range(n): L.append(Block(i, o, 2 if (j == 0 and k > 0) else 1)); i = o
        s.L = nn.Sequential(*L); s.fc = nn.Linear(i, nc); s.dp = nn.Dropout(0.2)
    def forward(s, x): return s.fc(s.dp(F.adaptive_avg_pool2d(s.L(s.stem(x)), 1).flatten(1)))


# ---------------- pre-activation WideResNet (Zagoruyko & Komodakis 2016) ----------------
class WBlock(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.b1 = bn(i); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b2 = bn(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False)
        s.sh = None if (st == 1 and i == o) else nn.Conv2d(i, o, 1, st, bias=False)
    def forward(s, x):
        a = F.relu(s.b1(x)); h = s.c1(a); h = s.c2(F.relu(s.b2(h)))
        return h + (x if s.sh is None else s.sh(a))


class WRN(nn.Module):
    def __init__(s, depth=16, k=8, nc=1025):
        super().__init__(); n = (depth - 4) // 6; ws = [16, 16 * k, 32 * k, 64 * k]
        s.stem = nn.Conv2d(1, ws[0], 3, 1, 1, bias=False)
        L = []; i = ws[0]
        for g in range(3):
            for j in range(n): L.append(WBlock(i, ws[g + 1], 2 if (j == 0 and g > 0) else 1)); i = ws[g + 1]
        s.L = nn.Sequential(*L); s.bo = bn(i); s.fc = nn.Linear(i, nc); s.dp = nn.Dropout(0.2)
    def forward(s, x): return s.fc(s.dp(F.adaptive_avg_pool2d(F.relu(s.bo(s.L(s.stem(x)))), 1).flatten(1)))


def make_net(arch='wrn16_8', w=64):
    if arch == 'r18': return R18(w)
    if arch.startswith('wrn'):
        d, k = arch[3:].split('_'); return WRN(int(d), int(k))
    raise ValueError(arch)


# ---------------- augmentation (all on device, x uint8 [B,32,32] -> normalized float [B,1,32,32]) ----------------
PEPPER = 25 / 255.  # the dataset's pepper value (exact spike at 25 in the histogram); salt is 255


def _bg(x): return x.flatten(1).median(1).values[:, None, None, None]


def _sig(x):
    """robust per-image noise sigma (MAD of horizontal differences), x [B,1,32,32] -> [B,1,1,1]"""
    d = (x[..., :, 1:] - x[..., :, :-1]).flatten(1)
    return ((d - d.median(1, keepdim=True).values).abs().median(1).values * 1.4826 / math.sqrt(2))[:, None, None, None]


def warp_fill(x, th, gen=None):
    """affine warp around the background level; regions coming from outside the frame are filled with bg + matched noise"""
    g = F.affine_grid(th, x.shape, align_corners=False); bgv = _bg(x)
    y = F.grid_sample(x - bgv, g, align_corners=False, padding_mode='zeros') + bgv
    valid = F.grid_sample(torch.ones_like(x), g, align_corners=False, padding_mode='zeros')
    return y + (1 - valid) * torch.randn(x.shape, device=x.device, generator=gen, dtype=x.dtype) * _sig(x)


def _blur(x, bs, r=2):
    B = x.shape[0]; k = torch.arange(-r, r + 1, device=x.device).float()
    k1 = torch.exp(-k[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
    return F.conv2d(F.pad(x.view(1, B, 32, 32), (r,) * 4, mode='replicate'), (k1[:, :, None] * k1[:, None, :])[:, None], groups=B).view(B, 1, 32, 32)


def aug(x, mode=None):
    mode = mode or AUG; dev = x.device; B = x.shape[0]; x = x.float()[:, None] / 255.
    R = lambda *s: torch.rand(*s, device=dev)
    big = R(B) < P_ROT
    ang = torch.where(big, (R(B) - .5) * math.pi, (R(B) - .5) * 2 * 0.26); sc = 1 + (R(B) - .5) * 0.3
    tx = (R(B) - .5) * 0.25; ty = (R(B) - .5) * 0.25
    fl = torch.where(R(B) < .5, -1., 1.)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sc * fl; th[:, 0, 1] = -torch.sin(ang) / sc; th[:, 1, 0] = torch.sin(ang) / sc * fl; th[:, 1, 1] = torch.cos(ang) / sc; th[:, 0, 2] = tx; th[:, 1, 2] = ty
    bgv = _bg(x); sg = _sig(x)
    x = warp_fill(x, th)
    if mode == 'base':
        x = x + torch.randn_like(x) * 0.03 * R(B, 1, 1, 1)
        return (x - 0.7) / 0.25
    # contrast reduction / brightness jitter around the background level (p=0.6): T3 contrast is ~0.55x of T1
    on = (R(B, 1, 1, 1) < .6).float()
    c = 1 + on * (0.55 + 0.7 * R(B, 1, 1, 1) - 1); b = on * (R(B, 1, 1, 1) - .5) * 0.12
    x = bgv + (x - bgv) * c + b
    # extra blur (p=0.25, sigma 0.3-0.9 px); the smoothed noise is restored below
    on = R(B) < .25
    if on.any():
        xb = _blur(x, 0.3 + 0.6 * R(B)); x = torch.where(on[:, None, None, None], xb, x)
    # resampling / blur / contrast shrink the native noise (sigma 10-37/255): add some back (p=0.6, sigma U(0,0.08))
    on = (R(B, 1, 1, 1) < .6).float()
    x = x + torch.randn_like(x) * (on * R(B, 1, 1, 1) * 0.08)
    # random erasing (p=0.35, second rect p=0.35 given the first; 2.5-6.5 px sides) filled with background + noise
    gi = torch.arange(32, device=dev).float()
    hit = R(B) < .35
    for on in (hit, hit & (R(B) < .35)):
        if not on.any(): continue
        h = 2.5 + 4 * R(B); w = 2.5 + 4 * R(B); cy = 4 + 24 * R(B); cx = 4 + 24 * R(B)
        m = ((gi[None, :, None] - cy[:, None, None]).abs() < h[:, None, None] / 2) & ((gi[None, None, :] - cx[:, None, None]).abs() < w[:, None, None] / 2)
        m = (m & on[:, None, None])[:, None]
        x = torch.where(m, bgv + torch.randn_like(x) * sg, x)
    x = x.clamp(0, 1)
    # salt-and-pepper (p=0.5, total rate up to 2.5%), salt 245 / pepper 25 as in the dataset
    on = (R(B, 1, 1, 1) < .5).float(); r = on * R(B, 1, 1, 1) * 0.0125
    u = R(*x.shape)
    x = torch.where(u < r, torch.full_like(x, 245 / 255.), torch.where(u > 1 - r, torch.full_like(x, PEPPER), x))
    return (x - 0.7) / 0.25


# ---------------- synthetic generator: 3-tier corruption model (inlined from src/gen_model.py) ----------------
TIERS = [
    dict(p=0.15, deg=30, trans=4.0, scale=(0.70, 1.08), aniso=0.07, p_shear=0.08, shear=0.25, blur=(0.40, 0.60), blur_pow=1.0,
         sigma=(10.5, 17.5), con=(117, 166), sp=(0.001, 0.011)),
    dict(p=0.35, deg=60, trans=6.5, scale=(0.69, 1.24), aniso=0.08, p_shear=0.18, shear=0.15, blur=(0.45, 0.95), blur_pow=1.7,
         sigma=(17.5, 27.0), con=(89, 147), sp=(0.005, 0.019)),
    dict(p=0.50, deg=90, trans=7.8, scale=(0.74, 1.29), aniso=0.09, p_shear=0.22, shear=0.30, blur=(0.55, 1.50), blur_pow=1.5,
         sigma=(26.0, 37.0), con=(71, 129), sp=(0.012, 0.028)),
]
COMMON = dict(bg=(185, 225), erase_p=0.8, erase_p2=0.35, erase_hw=(2.5, 6.5))


def synth_tier_t(masks, vi, gen_t=None, tiers=TIERS, common=COMMON):
    """masks (V,1,S,S) float tensor 0..1, vi (B,) long. Returns float (B,1,32,32) 0..255 (integer-valued)."""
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
        Er = cov(cy, h)[:, :, None] * cov(cx, w)[:, None, :] * on[:, None, None]
        m = m * (1 - Er[:, None])
    bs = tab('blur', 0) + (tab('blur', 1) - tab('blur', 0)) * R() ** tab('blur_pow'); k = torch.arange(-5, 6, device=dev).float()
    k1 = torch.exp(-k[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
    m = F.conv2d(F.pad(m.view(1, B, 32, 32), (5,) * 4, mode='replicate'), (k1[:, :, None] * k1[:, None, :])[:, None], groups=B).view(B, 1, 32, 32)
    bg = common['bg'][0] + (common['bg'][1] - common['bg'][0]) * R(); fg = bg - Ut('con')
    x = bg[:, None, None, None] + (fg - bg)[:, None, None, None] * m + torch.randn(m.shape, device=dev, generator=gen_t) * Ut('sigma')[:, None, None, None]
    x = x.round().clamp(0, 255)
    u = torch.rand(m.shape, device=dev, generator=gen_t) < Ut('sp')[:, None, None, None]; salt = torch.rand(m.shape, device=dev, generator=gen_t) < .5
    return torch.where(u, torch.where(salt, torch.full_like(x, 245.), torch.full_like(x, 25.)), x)


def prep(x): return (x.float()[:, None] / 255. - 0.7) / 0.25


def tta(x, deg, sc, gen=None):
    """rotate by deg (degrees) and zoom by sc; +-90 at sc 1 is an exact (lossless) rot90"""
    if sc == 1 and deg in (90, -90): return torch.rot90(x, 1 if deg > 0 else -1, [2, 3])
    B = x.shape[0]; th = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype); a = math.radians(deg); c, sn = math.cos(a) / sc, math.sin(a) / sc
    th[:, 0, 0] = c; th[:, 0, 1] = -sn; th[:, 1, 0] = sn; th[:, 1, 1] = c
    return warp_fill(x, th, gen)


# candidate TTA views (degrees, scale); each view is averaged with its horizontal flip
POOL = [(0, 1), (7, 1), (-7, 1), (0, 0.9), (0, 1.1), (30, 1), (-30, 1), (60, 1), (-60, 1), (90, 1), (-90, 1)]
_R = lambda *a: [(d, 1) for x in a for d in ((x, -x) if x else (0,))]
SETS = {'id': [(0, 1)], 'old5': POOL[:5], 'r30': _R(0, 30), 'r30_60': _R(0, 30, 60), 'r90only': _R(0, 90), 'r60_90': _R(0, 60, 90),
        'r30_60_90': _R(0, 30, 60, 90), 'r30_60_90+s': _R(0, 30, 60, 90) + [(0, 0.9), (0, 1.1)], 'all': POOL}
EST_VIEWS = 2 * len(SETS['r30_60_90'])   # forward passes per image assumed by the training-time budget


def predict(model, X, dev, views=((0, 1),), bs=1024, per_view=False):
    """per_view=False: (N,C) log-probs averaged over views x flips; True: list (one per view) of (N,C) float16 arrays."""
    model.eval(); out = []
    with torch.no_grad(), torch.autocast('cuda', dtype=AMP_DTYPE or torch.float16, enabled=AMP_DTYPE is not None):
        for k in range(0, len(X), bs):
            x = prep(torch.as_tensor(X[k:k + bs]).to(dev)); gen = torch.Generator(device=dev); gen.manual_seed(k)
            lo = 0; nv = 0; pv = []
            for ang, sc in views:
                xv = x if (ang == 0 and sc == 1) else tta(x, ang, sc, gen)
                l2 = sum(model(v.contiguous(memory_format=torch.channels_last)).float().log_softmax(1) for v in (xv, torch.flip(xv, [3]))) / 2
                if per_view: pv.append(l2.half().cpu())
                else: lo = lo + l2; nv += 1
            out.append(pv if per_view else (lo / nv).log_softmax(1).cpu())
    model.train()
    if per_view: return [torch.cat([o[j] for o in out]).numpy() for j in range(len(views))]
    return torch.cat(out).numpy()


def combine(pv, views):
    lo = sum(pv[POOL.index(v)].astype(np.float32) for v in views) / len(views)
    return torch.as_tensor(lo).log_softmax(1).numpy()


def topk(P, k=32):
    I = np.argpartition(-P, k, 1)[:, :k]; V = np.take_along_axis(P, I, 1); o = np.argsort(-V, 1)
    return np.take_along_axis(I, o, 1).astype(np.int16), np.take_along_axis(V, o, 1).astype(np.float16)



# ---------------- data ----------------
def find(D, name, override=None):
    if override:
        p = os.path.join(override, name) if os.path.isdir(override) else override
        if os.path.exists(p): return p
    for sub in ('', 'data', 'data/images', 'images', 'pseudo', 'masks', 'kaggle/pseudo_ds3', 'kaggle/sprite_masks_ds'):
        p = os.path.join(D, sub, name)
        if os.path.exists(p): return p
    raise FileNotFoundError(f'{name} not found under {D} (expected the colab/make_bundle.sh layout or the repo root)')


def load_data(a, t0):
    D = a.data
    As, pos = [], {}
    for j, part in enumerate(('train', 'test')):
        As.append(np.load(find(D, f'{part}_u8.npy')))
        for i, n in enumerate(open(find(D, f'{part}_names.txt')).read().split()): pos[n] = (j, i)

    def load(names):
        out = np.zeros((len(names), 32, 32), np.uint8)
        if not len(names): return out
        k = np.array([pos[os.path.basename(n)] for n in names]); part, idx = k[:, 0], k[:, 1]
        for j, A in enumerate(As):
            m = part == j
            if m.any(): out[m] = A[idx[m]]
        return out
    tr = pd.read_csv(find(D, 'train.csv')); te = pd.read_csv(find(D, 'test.csv'))
    pseudo_csv = find(D, 'pseudo_labels.csv', a.pseudo)
    mdir = os.path.dirname(find(D, 'masks.npz', a.masks))
    print('data', D, '| pseudo', pseudo_csv, '| masks', mdir, flush=True)
    lab = tr.dropna(subset=['pokemon_id1'])
    im = pd.concat([lab[['noisy_image1', 'pokemon_id1']].set_axis(['i', 'c'], axis=1), lab[['noisy_image2', 'pokemon_id2']].set_axis(['i', 'c'], axis=1)]).drop_duplicates('i').reset_index(drop=True)
    im['c'] = im.c.astype(int) - 1
    allimg = pd.unique(pd.concat([tr.noisy_image1, tr.noisy_image2]))
    unl = np.array(sorted(set(allimg) - set(im.i)))
    tst = np.array(sorted(pd.unique(pd.concat([te.noisy_image1, te.noisy_image2]))))
    ps = pd.read_csv(pseudo_csv)
    NC = a.smoke_nc
    if a.smoke:  # tiny subset: NC classes, a few hundred unl/test images (incl. some pseudo-labeled ones)
        im = im[im.c < NC].reset_index(drop=True)
        ps = ps[ps.label < NC]
        su = set(ps.name[ps.name.isin(set(unl))][:150]) | set(unl[:150]); st = set(ps.name[ps.name.isin(set(tst))][:150]) | set(tst[:150])
        unl = np.array(sorted(su)); tst = np.array(sorted(st))
    XL = load(im.i.values); XU = load(unl); XT = load(tst); del As
    print('loaded', XL.shape, XU.shape, XT.shape, round(time.time() - t0), flush=True)
    masks = np.load(mdir + '/masks.npz')['masks']; var = json.load(open(mdir + '/variants.json'))
    mix = json.load(open(mdir + '/form_mix.json'))  # per-class variant weights (template-fit counts, smoothed)
    ent_c, ent_v, ent_w = [], [], []
    for c in range(1025):
        if a.smoke and c >= NC: continue
        vs = var[str(c)]; w = np.array(mix[str(c)]['w'], float); assert mix[str(c)]['vids'] == vs
        w = w / w.sum(); ent_c += [c] * len(vs); ent_v += list(vs); ent_w += list(w / 1025)
    syn = (masks, np.array(ent_c), np.array(ent_v), np.array(ent_w))
    print('synthetic: masks', masks.shape, 'entries', len(ent_c), flush=True)
    return im, unl, tst, ps, XL, XU, XT, syn


# ---------------- misc ----------------
class Tee:
    def __init__(s, path): s.f = open(path, 'a'); s.o = sys.stdout
    def write(s, x): s.o.write(x); s.f.write(x)
    def flush(s): s.o.flush(); s.f.flush()


def atomic_save(obj, path):
    tmp = path + '.tmp'; torch.save(obj, tmp); os.replace(tmp, path)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', required=True, help='bundle dir (make_bundle.sh layout) or repo root')
    ap.add_argument('--out', required=True, help='output dir; put it on Google Drive so checkpoints survive preemption')
    ap.add_argument('--pseudo', default=None, help='override pseudo_labels.csv (file or dir)')
    ap.add_argument('--masks', default=None, help='override sprite-masks dir (masks.npz, variants.json, form_mix.json)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--arch', default='wrn16_8', help='wrn{depth}_{k} (e.g. wrn16_8, wrn28_10) | r18')
    ap.add_argument('--width', type=int, default=64, help='base width for r18')
    ap.add_argument('--budget_h', type=float, default=7.0, help='total wall-clock hours incl. data load + inference')
    ap.add_argument('--margin_min', type=float, default=10.0, help='safety margin (minutes) kept free at the end')
    ap.add_argument('--epochs', type=int, default=None, help='epoch cap (default 200; 2 with --smoke)')
    ap.add_argument('--batch', type=int, default=None, help='default: 512 (256 for >20M-param nets on <20 GB GPUs; 64 smoke)')
    ap.add_argument('--lr', type=float, default=None, help='peak lr (default 0.2*batch/256)')
    ap.add_argument('--wd', type=float, default=5e-4)
    ap.add_argument('--ema', type=float, default=0.9995)
    ap.add_argument('--mix_p', type=float, default=0.5)
    ap.add_argument('--warm', type=float, default=0.03)
    ap.add_argument('--aug', default='noise', choices=['noise', 'base'])
    ap.add_argument('--syn_frac', type=float, default=0.5, help='fraction of each batch that is synthetic')
    ap.add_argument('--p_rot', type=float, default=0.4, help='fraction of real images rotated uniformly in +-90 (else +-15)')
    ap.add_argument('--amp', default='auto', choices=['auto', 'bf16', 'fp16', 'off'])
    ap.add_argument('--compile', action='store_true', help='torch.compile the training forward (single GPU)')
    ap.add_argument('--ckpt_min', type=float, default=15.0, help='checkpoint interval in minutes')
    ap.add_argument('--resume', action='store_true', help='resume from --out/ckpt.pt if it exists')
    ap.add_argument('--keep_ckpt', action='store_true', help='keep ckpt.pt after a successful run (default: delete)')
    ap.add_argument('--smoke', action='store_true', help='tiny CPU run on a class subset')
    ap.add_argument('--smoke_nc', type=int, default=20)
    ap.add_argument('--threads', type=int, default=2, help='CPU threads in --smoke mode')
    a = ap.parse_args()
    if a.epochs is None: a.epochs = 2 if a.smoke else 200
    a.data = os.path.abspath(a.data); a.out = os.path.abspath(a.out)
    return a


# ---------------- main ----------------
def main():
    global AUG, P_ROT, AMP_DTYPE
    a = parse()
    os.makedirs(a.out, exist_ok=True); sys.stdout = Tee(os.path.join(a.out, 'train.log'))
    ck_path = os.path.join(a.out, 'ckpt.pt')
    ck = None
    if a.resume and os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location='cpu', weights_only=False)
        for k in ('arch', 'width', 'seed', 'syn_frac'):
            if ck['args'][k] != getattr(a, k): raise SystemExit(f'--resume: {k}={getattr(a, k)} differs from checkpoint ({ck["args"][k]})')
        print(f'RESUME from {ck_path}: step {ck["step"]} ep {ck["ep"]} used {ck["used_s"]:.0f}s done_training={ck["done"]}', flush=True)
    elif a.resume: print('--resume: no checkpoint found, starting fresh', flush=True)
    # virtual start time: on resume, time already used before the last checkpoint counts against the budget
    t0 = time.time() - (ck['used_s'] if ck else 0.)
    BUDGET = a.budget_h * 3600; MARGIN = a.margin_min * 60
    AUG, P_ROT = a.aug, a.p_rot
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = 'cuda' if (torch.cuda.is_available() and not a.smoke) else 'cpu'
    if a.smoke: torch.set_num_threads(a.threads)
    ngpu = torch.cuda.device_count() if dev == 'cuda' else 0
    gname = torch.cuda.get_device_name(0) if ngpu else 'cpu'
    gmem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30 if ngpu else 0
    if dev == 'cuda':
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        bf16_ok = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(0)[0] >= 8
        amp = {'auto': 'bf16' if bf16_ok else 'fp16', 'bf16': 'bf16', 'fp16': 'fp16', 'off': 'off'}[a.amp]
    else: amp = 'off'
    AMP_DTYPE = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'off': None}[amp]

    net = make_net(a.arch, a.width).to(dev).to(memory_format=torch.channels_last)
    npar = sum(p.numel() for p in net.parameters())
    BS = a.batch or (64 if a.smoke else (256 if (npar > 20e6 and 0 < gmem < 20) else 512))
    LR = a.lr or 0.2 * BS / 256
    print(f'device {dev} x{ngpu} {gname} {gmem:.0f}GB | amp {amp} | arch {a.arch} params {npar / 1e6:.2f}M | bs {BS} lr {LR} | '
          f'aug {AUG} p_rot {P_ROT} syn_frac {a.syn_frac} | seed {a.seed} | budget {a.budget_h}h | compile {a.compile}', flush=True)
    im, unl, tst, ps, XL, XU, XT, syn = load_data(a, t0)
    yL = im.c.values
    rng = np.random.RandomState(0)  # identical val split to cnn2a/cnn3a/cnn7a (7 per class)
    va = np.concatenate([rng.permutation(np.where(yL == c)[0])[:7] for c in range(1025)])
    trn = np.setdiff1d(np.arange(len(yL)), va)
    upos = {n: i for i, n in enumerate(unl)}; tpos = {n: i for i, n in enumerate(tst)}
    iu = ps.name.isin(upos); it = ps.name.isin(tpos); nL = len(XL)
    XP = np.concatenate([XU[[upos[n] for n in ps.name[iu]]], XT[[tpos[n] for n in ps.name[it]]]])
    yP = np.concatenate([ps.label.values[iu], ps.label.values[it]]).astype(np.int64); print('pseudo unl', iu.sum(), 'test', it.sum(), flush=True)
    XA = np.concatenate([XL, XP]); yA = np.concatenate([yL, yP]); trn = np.concatenate([trn, nL + np.arange(len(XP))]); del XP
    print('train size with pseudo', len(trn), flush=True)

    ema = copy.deepcopy(net).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=a.wd, nesterov=True)
    scaler = torch.amp.GradScaler('cuda', enabled=amp == 'fp16')
    BR = max(1, int(round(BS * (1 - a.syn_frac)))); BSY = BS - BR
    spe = len(trn) // BR; total = a.epochs * spe   # one epoch = every real training image once
    step = 0; ep = 0; p = 0.; t_end = t_tr0 = None; done = False; lr = LR; loss = torch.zeros(())
    if ck:
        net.load_state_dict(ck['net']); ema.load_state_dict(ck['ema']); opt.load_state_dict(ck['opt']); scaler.load_state_dict(ck['scaler'])
        step, ep, done = ck['step'], ck['ep'], ck['done']; total = ck['total']; BR, BSY = ck['BR'], ck['BSY']
        if ck['t_end_rel'] is not None: t_end = t0 + ck['t_end_rel']; t_tr0 = t0 + ck['t_tr0_rel']
        torch.set_rng_state(ck['rng_cpu']); np.random.set_state(ck['rng_np'])
        if dev == 'cuda' and ck.get('rng_cuda') is not None:
            try: torch.cuda.set_rng_state_all(ck['rng_cuda'])
            except Exception as e: print('cuda rng not restored:', e, flush=True)
        p = step / total if t_end is None else max(step / total, (time.time() - t_tr0) / (t_end - t_tr0))
        del ck
    model = nn.DataParallel(net) if ngpu > 1 else net
    emam = nn.DataParallel(ema) if ngpu > 1 else ema
    fmodel = torch.compile(net) if (a.compile and ngpu <= 1) else model   # training forward only
    Xg = torch.as_tensor(XA).to(dev); yg = torch.as_tensor(yA).to(dev); del XA
    Mg = torch.as_tensor(syn[0]).to(dev)[:, None].float() / 255.   # ~200 MB fp32
    ent_c = torch.as_tensor(syn[1], device=dev); ent_v = torch.as_tensor(syn[2], device=dev); ent_w = torch.as_tensor(syn[3], device=dev, dtype=torch.float)

    def syn_batch(n):
        e = torch.multinomial(ent_w, n, replacement=True)
        x = synth_tier_t(Mg, ent_v[e])
        return ((x / 255. - 0.7) / 0.25), ent_c[e]

    def save_ckpt(is_done):
        atomic_save(dict(net=net.state_dict(), ema=ema.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                         step=step, ep=ep, total=total, BR=BR, BSY=BSY, done=is_done, used_s=time.time() - t0,
                         t_end_rel=None if t_end is None else t_end - t0, t_tr0_rel=None if t_tr0 is None else t_tr0 - t0,
                         rng_cpu=torch.get_rng_state(), rng_np=np.random.get_state(),
                         rng_cuda=torch.cuda.get_rng_state_all() if dev == 'cuda' else None, args=vars(a)), ck_path)
        print(f'  ckpt saved: step {step} ep {ep} p {p:.3f} t {time.time() - t0:.0f}s', flush=True)

    ep_pars = list(net.parameters()); e_pars = list(ema.parameters())
    fb = [(e, b) for e, b in zip(ema.buffers(), net.buffers())]
    e_fb = [e for e, b in fb if e.is_floating_point()]; n_fb = [b for e, b in fb if e.is_floating_point()]
    i_fb = [(e, b) for e, b in fb if not e.is_floating_point()]
    n_pred = (len(XU) + len(XT)) * EST_VIEWS + 2 * len(va) * 2 * len(POOL)   # forward passes
    ep_start = ep; t_ck = time.time()
    while not done and p < 1 and step < total:
        t_ep = time.time()
        perm = torch.as_tensor(np.random.permutation(trn), device=dev)
        for k in range(0, spe * BR, BR):
            pt = step / total
            if t_end is not None: pt = max(pt, (time.time() - t_tr0) / (t_end - t_tr0))
            p = pt
            if p >= 1: break
            lr = LR * (0.1 + 0.9 * p / a.warm if p < a.warm else 0.5 * (1 + math.cos(math.pi * (p - a.warm) / (1 - a.warm))))
            for gr in opt.param_groups: gr['lr'] = lr
            q = perm[k:k + BR]; x = aug(Xg[q]); yy = yg[q]
            if BSY > 0:
                with torch.no_grad(): xs, ys_ = syn_batch(BSY)
                x = torch.cat([x, xs.to(x.dtype)]); yy = torch.cat([yy, ys_])
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=AMP_DTYPE or torch.float16, enabled=AMP_DTYPE is not None):
                if np.random.rand() < a.mix_p:
                    lam = float(np.random.beta(1, 1)); pi = torch.randperm(len(yy), device=dev)
                    x = lam * x + (1 - lam) * x[pi]; o = fmodel(x)
                    loss = lam * F.cross_entropy(o.float(), yy, label_smoothing=0.1) + (1 - lam) * F.cross_entropy(o.float(), yy[pi], label_smoothing=0.1)
                else:
                    loss = F.cross_entropy(fmodel(x).float(), yy, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            d = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(e_pars, ep_pars, 1 - d); torch._foreach_lerp_(e_fb, n_fb, 1 - d)
                for e, b in i_fb: e.copy_(b)
            step += 1
            if time.time() - t_ck > a.ckpt_min * 60: save_ckpt(False); t_ck = time.time()
        if dev == 'cuda': torch.cuda.synchronize()
        dt = time.time() - t_ep
        if ep == ep_start + 1 and t_end is None:  # the first epoch includes cudnn autotune / compile; time the second
            tau = dt / (spe * BS)  # train seconds per (real+synthetic) image
            infer_s = tau * n_pred * 0.45 + 120
            t_tr0 = time.time() - (ep + 1) * dt  # pretend training started at a steady pace
            t_end = t0 + BUDGET - MARGIN - infer_s
            print(f'epoch {dt:.1f}s; est inference {infer_s:.0f}s; time allows ~{(t_end - t_tr0) / dt:.0f} epochs (cap {a.epochs})', flush=True)
        ep += 1
        if ep % 5 == 0 or p >= 1 or a.smoke:
            pv = predict(emam, XL[va], dev, views=[(0, 1)]); pr = predict(model, XL[va], dev, views=[(0, 1)])
            print(ep, f'p {p:.3f} lr {lr:.4f} val acc ema {(pv.argmax(1) == yL[va]).mean():.4f} raw {(pr.argmax(1) == yL[va]).mean():.4f} loss {loss.item():.3f} ep_s {dt:.0f} t {time.time() - t0:.0f}', flush=True)
    if not done: done = True; save_ckpt(True)
    # final: per-view val log-probs for EMA and raw weights; pick (weights, TTA set) by val accuracy (tie: NLL),
    # restricted to sets whose test+unl inference fits in the remaining budget
    yv = yL[va]; res = []; t_v = time.time()
    PV = {'ema': predict(emam, XL[va], dev, POOL, per_view=True), 'raw': predict(model, XL[va], dev, POOL, per_view=True)}
    s_per = (time.time() - t_v) / max(1, 2 * len(va) * 2 * len(POOL))   # seconds per forward pass (image x view x flip)
    left = t0 + BUDGET - 300 - time.time(); max_v = left / max(1e-9, s_per * (len(XT) + len(XU)) * 2)
    print(f'val TTA: {s_per * 1e6:.1f} us/pass, time left {left:.0f}s -> at most ~{max_v:.1f} views for test+unl', flush=True)
    for wn in ('ema', 'raw'):
        for sn, vs in SETS.items():
            lp = combine(PV[wn], vs); acc = (lp.argmax(1) == yv).mean(); nll = -lp[np.arange(len(yv)), yv].mean()
            res.append((acc, -nll, wn, sn)); print(f'  {wn:3s} {sn:12s} views {len(vs):2d}  val acc {acc:.4f}  nll {nll:.4f}', flush=True)
    print('  single-view acc (ema/raw):', ' '.join(f'{v[0]}/{v[1]}:{(PV["ema"][j].argmax(1) == yv).mean():.3f}/{(PV["raw"][j].argmax(1) == yv).mean():.3f}' for j, v in enumerate(POOL)), flush=True)
    ok = [r for r in res if len(SETS[r[3]]) <= max(1, max_v)] or [r for r in res if r[3] == 'id']
    acc, _, wn, sn = max(ok); best = emam if wn == 'ema' else model; views = SETS[sn]; pv = combine(PV[wn], views); del PV
    print('BEST TTA:', wn, sn, views, 'val acc', acc, round(time.time() - t0), flush=True)
    O = lambda f: os.path.join(a.out, f)
    np.save(O('val_logp.npy'), pv.astype(np.float16)); np.save(O('val_y.npy'), yv)
    for nm, X in [('test', XT), ('unl', XU)]:
        I, V = topk(predict(best, X, dev, views)); np.savez_compressed(O(nm + '_top32.npz'), idx=I, logp=V)
        print('wrote', nm, I.shape, round(time.time() - t0), flush=True)
    pd.Series(tst).to_csv(O('test_names.csv'), index=False); pd.Series(unl).to_csv(O('unl_names.csv'), index=False)
    torch.save((ema if wn == 'ema' else net).state_dict(), O('net.pt'))
    json.dump(dict(args=vars(a), gpu=gname, amp=amp, batch=BS, lr=LR, params_M=npar / 1e6, epochs=ep, steps=step,
                   val_acc=float(acc), tta=sn, weights=wn, seconds=time.time() - t0), open(O('run.json'), 'w'), indent=1)
    if not a.keep_ckpt and os.path.exists(ck_path): os.remove(ck_path)
    print(f'done {time.time() - t0:.0f}s  VAL_ACC {acc:.4f} ({wn} {sn})', flush=True)


if __name__ == '__main__':
    main()
