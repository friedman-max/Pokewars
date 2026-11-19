# Pokewars v6 CNN6a: cnn4a (WRN-16-8, EMA, wall-clock budget, DataParallel) + on-the-fly synthetic images.
# Synthetic images: PokeAPI official-artwork / HOME silhouettes (dataset pokewars-sprite-masks: masks.npz, variants.json,
# form_mix.json) run through a torch port of the estimated corruption pipeline (flip, affine+shear, crop, random erasing,
# blur, fg/bg levels, Gaussian noise, 25/245 salt-and-pepper), generated on the GPU. Each batch is SYN_FRAC synthetic,
# the rest real labeled + pseudo-labeled images (cnn4a augmentation). Heavy-noise synthetic images are oversampled (P_HEAVY).
# Same I/O contract as cnn3a/cnn4a: test_top32.npz / unl_top32.npz, test_names.csv / unl_names.csv, val_logp.npy / val_y.npy.
# SMOKE=1 runs end to end on CPU from local data/images/*.npy and kaggle/sprite_masks_ds on a tiny class subset.
import os, glob, time, math, copy, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

E = os.environ.get
SMOKE = E('SMOKE', '0') == '1'
ARCH = E('ARCH', 'wrn16_8')          # wrn{depth}_{k} | r18 (cnn2a/3a net, width W)
W = int(E('W', '64'))
EP_MAX = int(E('EP', '2' if SMOKE else '200'))
BUDGET = float(E('BUDGET', str(7.0 * 3600)))   # total wall-clock seconds for the whole kernel
MARGIN = float(E('MARGIN', '900'))             # safety margin kept free at the end
SEED = int(E('SEED', '0'))
BS = int(E('BS', '64' if SMOKE else '512'))
LR = float(E('LR', str(0.2 * BS / 256)))       # cnn2a used peak 0.2 @ bs256
WD = float(E('WD', '5e-4'))
EMA_DECAY = float(E('EMA', '0.9995'))
MIX_P = float(E('MIX_P', '0.5'))
WARM = float(E('WARM', '0.03'))                # warmup fraction of progress
AUG = E('AUG', 'noise')                        # noise | base (cnn3a augmentation)
NC_SMOKE = int(E('SMOKE_NC', '20'))
SYN_FRAC = float(E('SYN_FRAC', '0.5'))         # fraction of each batch that is synthetic
P_HEAVY = float(E('P_HEAVY', '0.3'))           # fraction of synthetic images drawn with heavy noise (sigma 30-45)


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


def make_net(arch=ARCH, w=W):
    if arch == 'r18': return R18(w)
    if arch.startswith('wrn'):
        d, k = arch[3:].split('_'); return WRN(int(d), int(k))
    raise ValueError(arch)


# ---------------- augmentation (all on device, x uint8 [B,32,32] -> normalized float [B,1,32,32]) ----------------
PEPPER = 25 / 255.  # the dataset's pepper value (exact spike at 25 in the histogram); salt is 255


def _bg(x): return x.flatten(1).median(1).values[:, None, None, None]


def aug(x, mode=AUG):
    dev = x.device; B = x.shape[0]; x = x.float()[:, None] / 255.
    R = lambda *s: torch.rand(*s, device=dev)
    ang = (R(B) - .5) * 2 * 0.26; sc = 1 + (R(B) - .5) * 0.3
    tx = (R(B) - .5) * 0.25; ty = (R(B) - .5) * 0.25
    fl = torch.where(R(B) < .5, -1., 1.)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sc * fl; th[:, 0, 1] = -torch.sin(ang) / sc; th[:, 1, 0] = torch.sin(ang) / sc * fl; th[:, 1, 1] = torch.cos(ang) / sc; th[:, 0, 2] = tx; th[:, 1, 2] = ty
    g = F.affine_grid(th, x.shape, align_corners=False); bgv = _bg(x)
    x = F.grid_sample(x - bgv, g, align_corners=False, padding_mode='zeros') + bgv
    if mode == 'base':
        x = x + torch.randn_like(x) * 0.03 * R(B, 1, 1, 1)
        return (x - 0.7) / 0.25
    # contrast / brightness jitter around the background level (p=0.5)
    on = (R(B, 1, 1, 1) < .5).float()
    c = 1 + on * (R(B, 1, 1, 1) - .5) * 0.5; b = on * (R(B, 1, 1, 1) - .5) * 0.12
    x = bgv + (x - bgv) * c + b
    # bilinear resampling smooths the native noise (sigma 15-36/255): add some back (p=0.5, sigma U(0,0.06))
    on = (R(B, 1, 1, 1) < .5).float()
    x = x + torch.randn_like(x) * (on * R(B, 1, 1, 1) * 0.06)
    # random erasing (p=0.2, 2-10% area) filled with background + noise
    on = R(B) < .2
    if on.any():
        area = 1024 * (0.02 + 0.08 * R(B)); ar = torch.exp((R(B) - .5) * 1.386)
        h = (area * ar).sqrt().clamp(2, 16); w = (area / ar).sqrt().clamp(2, 16)
        cy = R(B) * 32; cx = R(B) * 32; ii = torch.arange(32, device=dev).float()
        m = ((ii[None, :, None] - cy[:, None, None]).abs() < h[:, None, None] / 2) & ((ii[None, None, :] - cx[:, None, None]).abs() < w[:, None, None] / 2)
        m = (m & on[:, None, None])[:, None]
        x = torch.where(m, bgv + torch.randn_like(x) * 0.08, x)
    x = x.clamp(0, 1)
    # salt-and-pepper (p=0.3, each up to 2%), matching the dataset's 255 / 25 spikes
    on = (R(B, 1, 1, 1) < .3).float(); r = on * R(B, 1, 1, 1) * 0.02
    u = R(*x.shape)
    x = torch.where(u < r, torch.ones_like(x), torch.where(u > 1 - r, torch.full_like(x, PEPPER), x))
    return (x - 0.7) / 0.25


# ---------------- synthetic generator (torch port of out/provenance/scripts/synth_torch.py) ----------------
# v4 defaults (estimated from real data, see provenance report)
SP = dict(deg=32, deg_tail=60, p_tail=0.1, scale=(0.68, 1.35), aniso=0.08, shear=0.12, trans=5.5,
          erase_p=0.5, erase_hw=(2.5, 6.5), blur=(0.3, 0.9), bg=(185, 228), fg=(50, 130), sigma=(13, 37),
          p_heavy=0.0, sigma_heavy=(30, 45), sp=(0.005, 0.025))
def synth_t(masks, vi, P=None, gen=None):
    """masks: (V,1,S,S) float tensor (0..1) on device; vi: (B,) long variant ids. returns float (B,1,32,32) in 0..255 (integer-valued)."""
    P = {**SP, **(P or {})}; dev = masks.device; B = len(vi)
    U = lambda lo, hi, *s: lo + (hi - lo) * torch.rand(*(s or (B,)), device=dev, generator=gen)
    fl = torch.where(torch.rand(B, device=dev, generator=gen) < .5, -1., 1.)
    tail = torch.rand(B, device=dev, generator=gen) < P['p_tail']
    ang = torch.where(tail, U(-P['deg_tail'], P['deg_tail']), U(-P['deg'], P['deg'])) * math.pi / 180
    s = U(*P['scale']); an = torch.exp(U(-P['aniso'], P['aniso'])); sh = U(-P['shear'], P['shear'])
    sx, sy = s * an, s / an
    # forward A = R @ Shear @ diag(sx*fl, sy); grid needs inverse
    c, sn = torch.cos(ang), torch.sin(ang)
    a11 = c * sx * fl + (-sn) * 0; a12 = c * sh * sy - sn * sy; a21 = sn * sx * fl; a22 = sn * sh * sy + c * sy
    det = a11 * a22 - a12 * a21
    i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
    tx = U(-P['trans'], P['trans']) * 2 / 32; ty = U(-P['trans'], P['trans']) * 2 / 32
    th = torch.stack([torch.stack([i11, i12, -(i11 * tx + i12 * ty)], 1), torch.stack([i21, i22, -(i21 * tx + i22 * ty)], 1)], 1)
    g = F.affine_grid(th, (B, 1, 32, 32), align_corners=False)
    m = F.grid_sample(masks[vi].float(), g, align_corners=False)        # B,1,32,32
    if P['erase_p'] > 0:
        cy, cx = U(4, 28), U(4, 28); h, w = U(*P['erase_hw']), U(*P['erase_hw'])
        gi = torch.arange(32, device=dev).float()
        cov = lambda cc, l: ((torch.minimum(gi[None] + 1, (cc + l / 2)[:, None]) - torch.maximum(gi[None], (cc - l / 2)[:, None])).clamp(0, 1))
        E = cov(cy, h)[:, :, None] * cov(cx, w)[:, None, :] * (torch.rand(B, device=dev, generator=gen) < P['erase_p']).float()[:, None, None]
        m = m * (1 - E[:, None])
    if P['blur']:
        bs = U(*P['blur']); k = torch.arange(-2, 3, device=dev).float()
        k1 = torch.exp(-k[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
        ker = (k1[:, :, None] * k1[:, None, :])[:, None]                 # B,1,5,5
        m = F.conv2d(F.pad(m.view(1, B, 32, 32), (2, 2, 2, 2), mode='replicate'), ker, groups=B).view(B, 1, 32, 32)
    bg = U(*P['bg'])[:, None, None, None]; fg = U(*P['fg'])[:, None, None, None]
    sig = U(*P['sigma'])
    if P['p_heavy'] > 0:
        hv = torch.rand(B, device=dev, generator=gen) < P['p_heavy']; sig = torch.where(hv, U(*P['sigma_heavy']), sig)
    x = bg + (fg - bg) * m + torch.randn(m.shape, device=dev, generator=gen) * sig[:, None, None, None]
    x = x.round().clamp(0, 255)
    rate = U(*P['sp'])[:, None, None, None]; u = torch.rand(m.shape, device=dev, generator=gen)
    salt = torch.rand(m.shape, device=dev, generator=gen) < .5
    x = torch.where(u < rate, torch.where(salt, torch.full_like(x, 245.), torch.full_like(x, 25.)), x)
    return x


def prep(x): return (x.float()[:, None] / 255. - 0.7) / 0.25


def tta(x, ang, sc):
    B = x.shape[0]; th = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype); c, sn = np.cos(ang) / sc, np.sin(ang) / sc
    th[:, 0, 0] = c; th[:, 0, 1] = -sn; th[:, 1, 0] = sn; th[:, 1, 1] = c
    g = F.affine_grid(th, x.shape, align_corners=False); bgv = _bg(x)
    return F.grid_sample(x - bgv, g, align_corners=False, padding_mode='zeros') + bgv


VIEWS = [(0, 1), (0.12, 1), (-0.12, 1), (0, 0.9), (0, 1.1)]


def predict(model, X, dev, views=VIEWS, bs=1024):
    model.eval(); out = []; amp = dev == 'cuda'
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        for k in range(0, len(X), bs):
            x = prep(torch.as_tensor(X[k:k + bs]).to(dev))
            lo = 0; nv = 0
            for ang, sc in views:
                xv = x if (ang == 0 and sc == 1) else tta(x, ang, sc)
                for v in (xv, torch.flip(xv, [3])):
                    lo = lo + model(v.contiguous(memory_format=torch.channels_last)).float().log_softmax(1); nv += 1
            out.append((lo / nv).log_softmax(1).cpu())
    model.train(); return torch.cat(out).numpy()


def topk(P, k=32):
    I = np.argpartition(-P, k, 1)[:, :k]; V = np.take_along_axis(P, I, 1); o = np.argsort(-V, 1)
    return np.take_along_axis(I, o, 1).astype(np.int16), np.take_along_axis(V, o, 1).astype(np.float16)


# ---------------- data ----------------
def load_data(t0):
    if SMOKE:
        here = os.path.dirname(os.path.abspath(__file__)); repo = os.path.abspath(os.path.join(here, '..', '..'))
        root = repo + '/data'; pseudo_csv = repo + '/kaggle/pseudo_ds3/pseudo_labels.csv'  # = dataset pokewars-v4-pseudo-labels
        arr = {}
        for part in ('train', 'test'):
            A = np.load(f'{root}/images/{part}_u8.npy', mmap_mode='r'); nm = open(f'{root}/images/{part}_names.txt').read().split()
            for i, n in enumerate(nm): arr[n] = (A, i)
        def load(names): return np.stack([arr[os.path.basename(p)][0][arr[os.path.basename(p)][1]] for p in names]) if len(names) else np.zeros((0, 32, 32), np.uint8)
        mdir = E('MASKS_DIR', repo + '/kaggle/sprite_masks_ds')  # exactly the files uploaded as pokewars-sprite-masks
    else:
        root = [d for d in glob.glob('/kaggle/input/*') if os.path.exists(d + '/train.csv')]
        if not root: root = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)]
        root = root[0]
        pp = glob.glob('/kaggle/input/**/pseudo_labels.csv', recursive=True); print('pseudo', pp, flush=True); pseudo_csv = pp[0]
        mdir = os.path.dirname(glob.glob('/kaggle/input/**/masks.npz', recursive=True)[0]); print('masks', mdir, flush=True)
        from PIL import Image
        from multiprocessing import Pool
        IDX = {}
        for dp, dn, fn in os.walk('/kaggle/input'):
            for f in fn:
                if f.endswith('.png'): IDX.setdefault(f, os.path.join(dp, f))
        print('indexed pngs', len(IDX), time.time() - t0, flush=True)
        global _IDX; _IDX = IDX
        def load(names):
            with Pool(8) as pool: return np.stack(pool.map(_ld, names, chunksize=512))
    print('root', root, flush=True)
    tr = pd.read_csv(root + '/train.csv'); te = pd.read_csv(root + '/test.csv')
    lab = tr.dropna(subset=['pokemon_id1'])
    im = pd.concat([lab[['noisy_image1', 'pokemon_id1']].set_axis(['i', 'c'], axis=1), lab[['noisy_image2', 'pokemon_id2']].set_axis(['i', 'c'], axis=1)]).drop_duplicates('i').reset_index(drop=True)
    im['c'] = im.c.astype(int) - 1
    allimg = pd.unique(pd.concat([tr.noisy_image1, tr.noisy_image2]))
    unl = np.array(sorted(set(allimg) - set(im.i)))
    tst = np.array(sorted(pd.unique(pd.concat([te.noisy_image1, te.noisy_image2]))))
    ps = pd.read_csv(pseudo_csv)
    if SMOKE:  # tiny subset: NC classes, a few hundred unl/test images (incl. some pseudo-labeled ones)
        im = im[im.c < NC_SMOKE].reset_index(drop=True)
        ps = ps[ps.label < NC_SMOKE]
        su = set(ps.name[ps.name.isin(set(unl))][:150]) | set(unl[:150]); st = set(ps.name[ps.name.isin(set(tst))][:150]) | set(tst[:150])
        unl = np.array(sorted(su)); tst = np.array(sorted(st))
    XL = load(im.i.values); XU = load(unl); XT = load(tst)
    print('loaded', XL.shape, XU.shape, XT.shape, round(time.time() - t0), flush=True)
    import json
    masks = np.load(mdir + '/masks.npz')['masks']; var = json.load(open(mdir + '/variants.json'))
    mix = json.load(open(mdir + '/form_mix.json'))  # per-class variant weights (template-fit counts, smoothed)
    ent_c, ent_v, ent_w = [], [], []
    for c in range(1025):
        if SMOKE and c >= NC_SMOKE: continue
        vs = var[str(c)]; w = np.array(mix[str(c)]['w'], float); assert mix[str(c)]['vids'] == vs
        w = w / w.sum(); ent_c += [c] * len(vs); ent_v += list(vs); ent_w += list(w / 1025)
    syn = (masks, np.array(ent_c), np.array(ent_v), np.array(ent_w))
    print('synthetic: masks', masks.shape, 'entries', len(ent_c), flush=True)
    return im, unl, tst, ps, XL, XU, XT, syn


_IDX = {}
def _ld(p):
    from PIL import Image
    return np.array(Image.open(_IDX[os.path.basename(p)]).convert('L'), dtype=np.uint8)


# ---------------- main ----------------
def main():
    t0 = time.time()
    torch.manual_seed(SEED); np.random.seed(SEED)
    if SMOKE:
        torch.set_num_threads(int(E('THREADS', '2'))); out_dir = E('OUT', 'out/cnn4dev/smoke'); os.makedirs(out_dir, exist_ok=True); os.chdir(out_dir)
    dev = 'cuda' if (torch.cuda.is_available() and not SMOKE) else 'cpu'
    ngpu = torch.cuda.device_count() if dev == 'cuda' else 0
    torch.backends.cudnn.benchmark = True
    print('device', dev, ngpu, [torch.cuda.get_device_name(i) for i in range(ngpu)], 'arch', ARCH, 'bs', BS, 'lr', LR, 'aug', AUG, flush=True)
    im, unl, tst, ps, XL, XU, XT, syn = load_data(t0)
    yL = im.c.values
    rng = np.random.RandomState(0)  # identical val split to cnn2a/cnn3a (7 per class)
    va = np.concatenate([rng.permutation(np.where(yL == c)[0])[:7] for c in range(1025)])
    trn = np.setdiff1d(np.arange(len(yL)), va)
    upos = {n: i for i, n in enumerate(unl)}; tpos = {n: i for i, n in enumerate(tst)}
    iu = ps.name.isin(upos); it = ps.name.isin(tpos); nL = len(XL)
    XP = np.concatenate([XU[[upos[n] for n in ps.name[iu]]], XT[[tpos[n] for n in ps.name[it]]]])
    yP = np.concatenate([ps.label.values[iu], ps.label.values[it]]).astype(np.int64); print('pseudo unl', iu.sum(), 'test', it.sum(), flush=True)
    XA = np.concatenate([XL, XP]); yA = np.concatenate([yL, yP]); trn = np.concatenate([trn, nL + np.arange(len(XP))]); del XP
    print('train size with pseudo', len(trn), flush=True)

    net = make_net().to(dev).to(memory_format=torch.channels_last)
    print('params', sum(p.numel() for p in net.parameters()) / 1e6, 'M', flush=True)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    model = nn.DataParallel(net) if ngpu > 1 else net
    emam = nn.DataParallel(ema) if ngpu > 1 else ema
    Xg = torch.as_tensor(XA).to(dev); yg = torch.as_tensor(yA).to(dev); del XA
    Mg = torch.as_tensor(syn[0]).to(dev)[:, None].float() / 255.   # ~200 MB fp32 on GPU
    ent_c = torch.as_tensor(syn[1], device=dev); ent_v = torch.as_tensor(syn[2], device=dev); ent_w = torch.as_tensor(syn[3], device=dev, dtype=torch.float)
    BR = max(1, int(round(BS * (1 - SYN_FRAC)))); BSY = BS - BR
    def syn_batch(n):
        e = torch.multinomial(ent_w, n, replacement=True)
        x = synth_t(Mg, ent_v[e], {'p_heavy': P_HEAVY})
        return ((x / 255. - 0.7) / 0.25), ent_c[e]
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=WD, nesterov=True)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    ep_pars = list(net.parameters()); e_pars = list(ema.parameters())
    fb = [(e, b) for e, b in zip(ema.buffers(), net.buffers())]
    e_fb = [e for e, b in fb if e.is_floating_point()]; n_fb = [b for e, b in fb if e.is_floating_point()]
    i_fb = [(e, b) for e, b in fb if not e.is_floating_point()]
    spe = len(trn) // BR; total = EP_MAX * spe   # one epoch = every real training image once
    n_pred = len(XU) + len(XT) + 2 * len(va)
    t_end = None  # wall-clock end of training, set after the first timed epoch
    step = 0; ep = 0; p = 0.
    while p < 1 and step < total:
        t_ep = time.time()
        perm = torch.as_tensor(np.random.permutation(trn), device=dev)
        for k in range(0, spe * BR, BR):
            pt = step / total
            if t_end is not None: pt = max(pt, (time.time() - t_tr0) / (t_end - t_tr0))
            p = pt
            if p >= 1: break
            lr = LR * (0.1 + 0.9 * p / WARM if p < WARM else 0.5 * (1 + math.cos(math.pi * (p - WARM) / (1 - WARM))))
            for gr in opt.param_groups: gr['lr'] = lr
            q = perm[k:k + BR]; x = aug(Xg[q]); yy = yg[q]
            if BSY > 0:
                with torch.no_grad(): xs, ys_ = syn_batch(BSY)
                x = torch.cat([x, xs.to(x.dtype)]); yy = torch.cat([yy, ys_])
            x = x.contiguous(memory_format=torch.channels_last)
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                if np.random.rand() < MIX_P:
                    lam = float(np.random.beta(1, 1)); pi = torch.randperm(len(yy), device=dev)
                    x = lam * x + (1 - lam) * x[pi]; o = model(x)
                    loss = lam * F.cross_entropy(o.float(), yy, label_smoothing=0.1) + (1 - lam) * F.cross_entropy(o.float(), yy[pi], label_smoothing=0.1)
                else:
                    loss = F.cross_entropy(model(x).float(), yy, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            d = min(EMA_DECAY, (1 + step) / (10 + step))
            with torch.no_grad():
                torch._foreach_lerp_(e_pars, ep_pars, 1 - d); torch._foreach_lerp_(e_fb, n_fb, 1 - d)
                for e, b in i_fb: e.copy_(b)
            step += 1
        if dev == 'cuda': torch.cuda.synchronize()
        dt = time.time() - t_ep
        if ep == 1 and t_end is None:  # epoch 0 includes cudnn autotune; time epoch 1
            tau = dt / (spe * BS)  # train seconds per (real+synthetic) image
            infer_s = tau * n_pred * 10 * 0.45 + 120
            t_tr0 = time.time() - (ep + 1) * dt  # pretend training started at a steady pace
            t_end = t0 + BUDGET - MARGIN - infer_s
            est_ep = (t_end - t_tr0) / dt
            print(f'epoch {dt:.1f}s; est inference {infer_s:.0f}s; time allows ~{est_ep:.0f} epochs (cap {EP_MAX})', flush=True)
        ep += 1
        if ep % 5 == 0 or p >= 1 or SMOKE:
            pv = predict(emam, XL[va], dev, views=[(0, 1)]); pr = predict(model, XL[va], dev, views=[(0, 1)])
            print(ep, f'p {p:.3f} lr {lr:.4f} val acc ema {(pv.argmax(1) == yL[va]).mean():.4f} raw {(pr.argmax(1) == yL[va]).mean():.4f} loss {loss.item():.3f} ep_s {dt:.0f} t {time.time() - t0:.0f}', flush=True)
        if ep % 20 == 0: torch.save(ema.state_dict(), 'net_ema.pt')
    # final: pick EMA vs raw weights on val (10-view TTA), then predict everything with the winner
    pe = predict(emam, XL[va], dev); pr = predict(model, XL[va], dev)
    ae = (pe.argmax(1) == yL[va]).mean(); ar = (pr.argmax(1) == yL[va]).mean()
    use_ema = ae >= ar; best = emam if use_ema else model; pv = pe if use_ema else pr
    print('final val acc (10-view TTA) ema', ae, 'raw', ar, '-> using', 'ema' if use_ema else 'raw', round(time.time() - t0), flush=True)
    np.save('val_logp.npy', pv.astype(np.float16)); np.save('val_y.npy', yL[va])
    for nm, X in [('test', XT), ('unl', XU)]:
        I, V = topk(predict(best, X, dev)); np.savez_compressed(nm + '_top32.npz', idx=I, logp=V)
        print('wrote', nm, I.shape, round(time.time() - t0), flush=True)
    pd.Series(tst).to_csv('test_names.csv', index=False); pd.Series(unl).to_csv('unl_names.csv', index=False)
    torch.save((ema if use_ema else net).state_dict(), 'net.pt'); print('done', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
