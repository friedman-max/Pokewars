# Pokewars v5 CNN5a: cnn4a (WideResNet-16-8, EMA, wall-clock schedule, 2-GPU DataParallel) + low-SNR robustness.
# Same I/O contract as cnn3a/cnn4a: reads pseudo_labels.csv (name,label; 0-indexed labels; unl-train and test images),
# writes test_top32.npz / unl_top32.npz (idx int16, logp float16), test_names.csv / unl_names.csv, val_logp.npy / val_y.npy.
# New vs cnn4a (switches below; defaults chosen by the CPU A/B in out/cnn5dev/):
#   MED   : 2-channel input [image, 3x3 median of image], median computed inside the net (so aug/TTA/mixup unchanged)
#   AUG   : 'heavy' = lower contrast, stronger gaussian noise, salt up to the observed ~8%
#   OVS   : extra copies per epoch of lowest-SNR-tercile training images (SNR as in out/erran/scripts/feat.py)
#   also writes val_snr.npy and prints val accuracy on the lowest-SNR third.
# SMOKE=1 runs end to end on CPU from the local data/images/*.npy copies on a tiny class subset.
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
AUG = E('AUG', 'noise')                        # noise | heavy | base (cnn3a augmentation)
MED = int(E('MED', '0'))                       # 1: add 3x3-median channel
BLUR = float(E('BLUR', '0'))                   # prob. of gaussian-blur augmentation
OVS = int(E('OVS', '0'))                       # extra copies of low-SNR-tercile train images per epoch
NC_SMOKE = int(E('SMOKE_NC', '20'))
NTTA = int(E('NTTA', '20'))                    # final TTA views (10 = cnn4a's set, 20 adds +-0.06/+-0.2 rad and scale .95)


def bn(c): return nn.BatchNorm2d(c)


def median3(x):
    """3x3 median, edge-replicate padding (== scipy median_filter mode='reflect' for size 3). x [B,C,H,W] float."""
    B, C, H, Wd = x.shape
    u = F.unfold(F.pad(x, (1, 1, 1, 1), mode='replicate'), 3)  # [B, C*9, H*W]
    return u.view(B, C, 9, H * Wd).median(2).values.view(B, C, H, Wd)


class MedIn(nn.Module):
    """Wraps a 2-input-channel net: feeds [x, median3(x)] (x is the normalized 1-channel image)."""
    def __init__(s, net): super().__init__(); s.net = net
    def forward(s, x): return s.net(torch.cat([x, median3(x.float()).to(x.dtype)], 1))


# ---------------- cnn2a/cnn3a ResNet18 (kept for comparison / fallback) ----------------
class Block(nn.Module):
    def __init__(s, i, o, st):
        super().__init__(); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b1 = bn(o); s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.b2 = bn(o)
        s.sh = nn.Sequential() if st == 1 and i == o else nn.Sequential(nn.Conv2d(i, o, 1, st, bias=False), bn(o))
    def forward(s, x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x))))) + s.sh(x))


class R18(nn.Module):
    def __init__(s, w=64, nb=(2, 2, 2, 2), nc=1025, cin=1):
        super().__init__(); s.stem = nn.Sequential(nn.Conv2d(cin, w, 3, 1, 1, bias=False), bn(w), nn.ReLU())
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
    def __init__(s, depth=16, k=8, nc=1025, cin=1):
        super().__init__(); n = (depth - 4) // 6; ws = [16, 16 * k, 32 * k, 64 * k]
        s.stem = nn.Conv2d(cin, ws[0], 3, 1, 1, bias=False)
        L = []; i = ws[0]
        for g in range(3):
            for j in range(n): L.append(WBlock(i, ws[g + 1], 2 if (j == 0 and g > 0) else 1)); i = ws[g + 1]
        s.L = nn.Sequential(*L); s.bo = bn(i); s.fc = nn.Linear(i, nc); s.dp = nn.Dropout(0.2)
    def forward(s, x): return s.fc(s.dp(F.adaptive_avg_pool2d(F.relu(s.bo(s.L(s.stem(x)))), 1).flatten(1)))


def make_net(arch=ARCH, w=W, med=MED, nc=1025):
    cin = 2 if med else 1
    if arch == 'r18': net = R18(w, nc=nc, cin=cin)
    elif arch.startswith('wrn'):
        d, k = arch[3:].split('_'); net = WRN(int(d), int(k), nc=nc, cin=cin)
    else: raise ValueError(arch)
    return MedIn(net) if med else net


# ---------------- augmentation (all on device, x uint8 [B,32,32] -> normalized float [B,1,32,32]) ----------------
PEPPER = 25 / 255.  # the dataset's pepper value (exact spike at 25 in the histogram); salt is 255


def _bg(x): return x.flatten(1).median(1).values[:, None, None, None]


def _mad(x):
    """robust per-image noise sigma: 1.4826 * median |x - median3(x)|, shape [B,1,1,1]"""
    return ((x - median3(x)).abs().flatten(1).median(1).values * 1.4826)[:, None, None, None]


def aug(x, mode=AUG):
    dev = x.device; B = x.shape[0]; x = x.float()[:, None] / 255.
    R = lambda *s: torch.rand(*s, device=dev)
    ang = (R(B) - .5) * 2 * 0.26; sc = 1 + (R(B) - .5) * 0.3
    tx = (R(B) - .5) * 0.25; ty = (R(B) - .5) * 0.25
    fl = torch.where(R(B) < .5, -1., 1.)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sc * fl; th[:, 0, 1] = -torch.sin(ang) / sc; th[:, 1, 0] = torch.sin(ang) / sc * fl; th[:, 1, 1] = torch.cos(ang) / sc; th[:, 0, 2] = tx; th[:, 1, 2] = ty
    g = F.affine_grid(th, x.shape, align_corners=False); bgv = _bg(x)
    mt = mode == 'match'
    if mt:  # native noise level / salt / pepper fractions, restored after resampling (bilinear warp smooths them away)
        n0 = _mad(x); s0 = (x > 254.5 / 255).float().mean((1, 2, 3), keepdim=True); p0 = ((x - PEPPER).abs() < .5 / 255).float().mean((1, 2, 3), keepdim=True)
    x = F.grid_sample(x - bgv, g, align_corners=False, padding_mode='zeros') + bgv
    if mode == 'base':
        x = x + torch.randn_like(x) * 0.03 * R(B, 1, 1, 1)
        return (x - 0.7) / 0.25
    hv = mode in ('heavy', 'match')
    if BLUR > 0:  # gaussian blur, sigma U(0.4,1.0), 5x5 separable, prob BLUR
        on = R(B) < BLUR
        if on.any():
            sg = 0.4 + 0.6 * R(B, 1); kk = torch.exp(-(torch.arange(5, device=dev).float() - 2)[None] ** 2 / (2 * sg ** 2)); kk = kk / kk.sum(1, keepdim=True)
            xb = F.pad(x - bgv, (2, 2, 2, 2)).view(1, B, 36, 36)
            xb = F.conv2d(xb, kk.view(B, 1, 1, 5), groups=B); xb = F.conv2d(xb, kk.view(B, 1, 5, 1), groups=B).view(B, 1, 32, 32) + bgv
            x = torch.where(on[:, None, None, None], xb, x)
    # contrast / brightness jitter around the background level (noise: p=0.5, c in [.75,1.25]; heavy: p=0.6, c in [.4,1.25])
    on = (R(B, 1, 1, 1) < (.6 if hv else .5)).float()
    c = 1 + on * ((R(B, 1, 1, 1) * 0.85 - 0.6) if hv else (R(B, 1, 1, 1) - .5) * 0.5); b = on * (R(B, 1, 1, 1) - .5) * 0.12
    x = bgv + (x - bgv) * c + b
    # bilinear resampling smooths the native noise (sigma 15-36/255): add some back (noise: p=0.5, sigma U(0,0.06); heavy: p=0.7, U(0,0.10))
    if mt:  # bring noise back to n0 * f, f = 1 (p .5) or U(1, 1.6)
        f = 1 + (R(B, 1, 1, 1) < .5).float() * R(B, 1, 1, 1) * 0.6
        x = x + torch.randn_like(x) * ((n0 * f) ** 2 - _mad(x) ** 2).clamp_min(0).sqrt()
    else:
        on = (R(B, 1, 1, 1) < (.7 if hv else .5)).float()
        x = x + torch.randn_like(x) * (on * R(B, 1, 1, 1) * (0.10 if hv else 0.06))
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
    # salt-and-pepper matching the dataset's 255 / 25 spikes (noise: p=0.3, each up to 2%;
    # heavy: p=0.5, salt up to 8% (data: 255-fraction median 1.3%, p90 6%, p99 11%), pepper up to 2%)
    if mt:  # native salt/pepper fractions, plus extra (p .5: salt U(0,4%), pepper U(0,1%))
        on = (R(B, 1, 1, 1) < .5).float(); rs = s0 + on * R(B, 1, 1, 1) * 0.04; rp = p0 + on * R(B, 1, 1, 1) * 0.01
    else:
        on = (R(B, 1, 1, 1) < (.5 if hv else .3)).float(); rs = on * R(B, 1, 1, 1) * (0.08 if hv else 0.02); rp = on * R(B, 1, 1, 1) * 0.02
    u = R(*x.shape)
    x = torch.where(u < rs, torch.ones_like(x), torch.where(u > 1 - rp, torch.full_like(x, PEPPER), x))
    return (x - 0.7) / 0.25


def otsu_t(h):
    """Otsu threshold per row of a [B,256] histogram (same as out/erran/scripts/feat.py)."""
    p = h / h.sum(1, keepdim=True); w = p.cumsum(1); mu = (p * torch.arange(256., device=h.device)).cumsum(1); mt = mu[:, -1:]
    return ((mt * w - mu) ** 2 / (w * (1 - w)).clamp_min(1e-12)).argmax(1)


def snr(X, bs=4096, dev='cpu'):
    """Per-image SNR = (bg - fg median-filtered level) / (1.4826 * MAD of image - median3), like erran feat.py. NaN if degenerate."""
    out = []
    for k in range(0, len(X), bs):
        im = torch.as_tensor(np.asarray(X[k:k + bs])).to(dev).double()[:, None]; md = median3(im)[:, 0]; im = im[:, 0]; B = len(im)
        h = torch.zeros(B, 256, dtype=torch.float64, device=dev).scatter_add_(1, md.flatten(1).long(), torch.ones(B, 1024, dtype=torch.float64, device=dev))
        t = otsu_t(h); fg = md < t[:, None, None]; nf = fg.flatten(1).sum(1)
        c = (md * ~fg).flatten(1).sum(1) / (1024 - nf).clamp_min(1) - (md * fg).flatten(1).sum(1) / nf.clamp_min(1)
        nz = (im - md).abs().flatten(1).quantile(0.5, dim=1) * 1.4826
        s = c / nz.clamp_min(1); s[(nf < 5) | (1024 - nf < 5)] = float('nan'); out.append(s.float().cpu())
    return torch.cat(out).numpy()


def prep(x): return (x.float()[:, None] / 255. - 0.7) / 0.25


def tta(x, ang, sc):
    B = x.shape[0]; th = torch.zeros(B, 2, 3, device=x.device, dtype=x.dtype); c, sn = np.cos(ang) / sc, np.sin(ang) / sc
    th[:, 0, 0] = c; th[:, 0, 1] = -sn; th[:, 1, 0] = sn; th[:, 1, 1] = c
    g = F.affine_grid(th, x.shape, align_corners=False); bgv = _bg(x)
    return F.grid_sample(x - bgv, g, align_corners=False, padding_mode='zeros') + bgv


VIEWS10 = [(0, 1), (0.12, 1), (-0.12, 1), (0, 0.9), (0, 1.1)]
VIEWS = VIEWS10 + ([(0.06, 1), (-0.06, 1), (0.2, 1), (-0.2, 1), (0, 0.95)] if NTTA >= 20 else [])  # x2 with h-flip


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
        root = repo + '/data'; pseudo_csv = repo + '/kaggle/pseudo_ds3/pseudo_labels.csv'
        arr = {}
        for part in ('train', 'test'):
            A = np.load(f'{root}/images/{part}_u8.npy', mmap_mode='r'); nm = open(f'{root}/images/{part}_names.txt').read().split()
            for i, n in enumerate(nm): arr[n] = (A, i)
        def load(names): return np.stack([arr[os.path.basename(p)][0][arr[os.path.basename(p)][1]] for p in names]) if len(names) else np.zeros((0, 32, 32), np.uint8)
    else:
        root = [d for d in glob.glob('/kaggle/input/*') if os.path.exists(d + '/train.csv')]
        if not root: root = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)]
        root = root[0]
        pp = glob.glob('/kaggle/input/**/pseudo_labels.csv', recursive=True); print('pseudo', pp, flush=True); pseudo_csv = pp[0]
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
    return im, unl, tst, ps, XL, XU, XT


_IDX = {}
def _ld(p):
    from PIL import Image
    return np.array(Image.open(_IDX[os.path.basename(p)]).convert('L'), dtype=np.uint8)


# ---------------- main ----------------
def main():
    t0 = time.time()
    torch.manual_seed(SEED); np.random.seed(SEED)
    if SMOKE:
        torch.set_num_threads(int(E('THREADS', '2'))); out_dir = E('OUT', 'out/cnn5dev/smoke'); os.makedirs(out_dir, exist_ok=True); os.chdir(out_dir)
    dev = 'cuda' if (torch.cuda.is_available() and not SMOKE) else 'cpu'
    ngpu = torch.cuda.device_count() if dev == 'cuda' else 0
    torch.backends.cudnn.benchmark = True
    print('device', dev, ngpu, [torch.cuda.get_device_name(i) for i in range(ngpu)], 'arch', ARCH, 'bs', BS, 'lr', LR, 'aug', AUG, 'med', MED, 'blur', BLUR, 'ovs', OVS, flush=True)
    im, unl, tst, ps, XL, XU, XT = load_data(t0)
    yL = im.c.values
    rng = np.random.RandomState(0)  # identical val split to cnn2a/cnn3a (7 per class)
    va = np.concatenate([rng.permutation(np.where(yL == c)[0])[:7] for c in range(1025)])
    trn = np.setdiff1d(np.arange(len(yL)), va)
    upos = {n: i for i, n in enumerate(unl)}; tpos = {n: i for i, n in enumerate(tst)}
    iu = ps.name.isin(upos); it = ps.name.isin(tpos); nL = len(XL)
    XP = np.concatenate([XU[[upos[n] for n in ps.name[iu]]], XT[[tpos[n] for n in ps.name[it]]]])
    yP = np.concatenate([ps.label.values[iu], ps.label.values[it]]).astype(np.int64); print('pseudo unl', iu.sum(), 'test', it.sum(), flush=True)
    XA = np.concatenate([XL, XP]); yA = np.concatenate([yL, yP]); trn = np.concatenate([trn, nL + np.arange(len(XP))]); del XP
    S = snr(XA, dev=dev); thr = np.nanpercentile(S[:nL], 100 / 3.); S = np.where(np.isnan(S), np.nanmedian(S), S)
    vlow = S[va] < thr; low = trn[S[trn] < thr]
    print(f'SNR low-tercile threshold {thr:.3f}; low-SNR share of train {len(low) / len(trn):.3f}, of val {vlow.mean():.3f}', round(time.time() - t0), flush=True)
    if OVS > 0: trn = np.concatenate([trn] + [low] * OVS)
    print('train size with pseudo', len(trn), '(incl. low-SNR oversampling x', OVS, ')', flush=True)
    accs = lambda P_: f'{(P_.argmax(1) == yL[va]).mean():.4f}/{(P_.argmax(1) == yL[va])[vlow].mean():.4f}'

    net = make_net().to(dev).to(memory_format=torch.channels_last)
    print('params', sum(p.numel() for p in net.parameters()) / 1e6, 'M', flush=True)
    ema = copy.deepcopy(net).eval()
    for p in ema.parameters(): p.requires_grad_(False)
    model = nn.DataParallel(net) if ngpu > 1 else net
    emam = nn.DataParallel(ema) if ngpu > 1 else ema
    Xg = torch.as_tensor(XA).to(dev); yg = torch.as_tensor(yA).to(dev); del XA
    opt = torch.optim.SGD(net.parameters(), lr=LR, momentum=0.9, weight_decay=WD, nesterov=True)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    ep_pars = list(net.parameters()); e_pars = list(ema.parameters())
    fb = [(e, b) for e, b in zip(ema.buffers(), net.buffers())]
    e_fb = [e for e, b in fb if e.is_floating_point()]; n_fb = [b for e, b in fb if e.is_floating_point()]
    i_fb = [(e, b) for e, b in fb if not e.is_floating_point()]
    spe = len(trn) // BS; total = EP_MAX * spe
    n_pred = len(XU) + len(XT) + 2 * len(va)
    t_end = None  # wall-clock end of training, set after the first timed epoch
    step = 0; ep = 0; p = 0.
    while p < 1 and step < total:
        t_ep = time.time()
        perm = torch.as_tensor(np.random.permutation(trn), device=dev)
        for k in range(0, spe * BS, BS):
            pt = step / total
            if t_end is not None: pt = max(pt, (time.time() - t_tr0) / (t_end - t_tr0))
            p = pt
            if p >= 1: break
            lr = LR * (0.1 + 0.9 * p / WARM if p < WARM else 0.5 * (1 + math.cos(math.pi * (p - WARM) / (1 - WARM))))
            for gr in opt.param_groups: gr['lr'] = lr
            q = perm[k:k + BS]; x = aug(Xg[q]).contiguous(memory_format=torch.channels_last); yy = yg[q]
            with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
                if np.random.rand() < MIX_P:
                    lam = float(np.random.beta(1, 1)); pi = torch.randperm(len(q), device=dev)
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
            tau = dt / (spe * BS)  # train seconds per image
            infer_s = tau * n_pred * 2 * len(VIEWS) * 0.45 + 120
            t_tr0 = time.time() - (ep + 1) * dt  # pretend training started at a steady pace
            t_end = t0 + BUDGET - MARGIN - infer_s
            est_ep = (t_end - t_tr0) / dt
            print(f'epoch {dt:.1f}s; est inference {infer_s:.0f}s; time allows ~{est_ep:.0f} epochs (cap {EP_MAX})', flush=True)
        ep += 1
        if ep % 5 == 0 or p >= 1 or SMOKE:
            pv = predict(emam, XL[va], dev, views=[(0, 1)]); pr = predict(model, XL[va], dev, views=[(0, 1)])
            print(ep, f'p {p:.3f} lr {lr:.4f} val acc all/lowSNR ema {accs(pv)} raw {accs(pr)} loss {loss.item():.3f} ep_s {dt:.0f} t {time.time() - t0:.0f}', flush=True)
        if ep % 20 == 0: torch.save(ema.state_dict(), 'net_ema.pt')
    # final: pick EMA vs raw weights on val (10-view TTA), then predict everything with the winner
    pe = predict(emam, XL[va], dev); pr = predict(model, XL[va], dev)
    ae = (pe.argmax(1) == yL[va]).mean(); ar = (pr.argmax(1) == yL[va]).mean()
    use_ema = ae >= ar; best = emam if use_ema else model; pv = pe if use_ema else pr
    print(f'final val acc ({2 * len(VIEWS)}-view TTA) ema', ae, 'raw', ar, '-> using', 'ema' if use_ema else 'raw', 'all/lowSNR', accs(pv), round(time.time() - t0), flush=True)
    np.save('val_logp.npy', pv.astype(np.float16)); np.save('val_y.npy', yL[va]); np.save('val_snr.npy', S[va].astype(np.float32))
    for nm, X in [('test', XT), ('unl', XU)]:
        I, V = topk(predict(best, X, dev)); np.savez_compressed(nm + '_top32.npz', idx=I, logp=V)
        print('wrote', nm, I.shape, round(time.time() - t0), flush=True)
    pd.Series(tst).to_csv('test_names.csv', index=False); pd.Series(unl).to_csv('unl_names.csv', index=False)
    torch.save((ema if use_ema else net).state_dict(), 'net.pt'); print('done', time.time() - t0, flush=True)


if __name__ == '__main__':
    main()
