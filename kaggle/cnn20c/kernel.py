# Pokewars t20 CNN round 2 (kaggle/cnn20c): CONTINUES the round-1 models (kernel output pokewars-t20-cnn w{g}_raw.pt) with a new
# cosine cycle at a lower peak LR (0.06), new seeds, and fixed EMA (float BN buffers are averaged, not copied).
# Round 1: two independent WideResNets (one per T4, forked worker processes) trained on real labeled + non-held
# pseudo-labeled train images plus unlimited synthetic images from the CALIBRATED generator:
#   style rows = the 4100 labeled wide-box truth fits (joint flip/ang/scale/aniso/shear/tx/ty/blur/fg/bg/sig/eps + measured S&P),
#   rendered with the template fitter's own forward model (tgpu a2: affine grid_sample of the 96x96 mask, Gaussian blur,
#   fg/bg, noise sd sqrt(sig^2 + 0.25^2 |grad mu|^2), eps uniform outliers, 0..2 erased rectangles (2..9 px, bg + sig noise),
#   clip/round, salt 245 / pepper 25); variants per class from the labfit kind-usage rates (src/t20_genparams.py).
# Test images and held images are never trained on (pseudo labels restricted to train images; pokewars-v4-pseudo-labels has no held).
# Outputs: w{g}_{test,unl}_top32.npz, w{g}_val_logp.npy, ens_{test,unl}_top32.npz (prob-mean of both workers), *_names.csv, val_y.npy,
#          w{g}_ema.pt.   SMOKE=1: CPU end-to-end on local data.  GEN_DUMP=1 (with SMOKE): write synthetic samples and exit.
import os, sys, glob, time, math, copy, json, numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F

E = os.environ.get
SMOKE = E('SMOKE', '0') == '1'
BUDGET = float(E('BUDGET', str(11.0 * 3600)))      # wall clock for the whole kernel
RESERVE = float(E('RESERVE', str(55 * 60)))        # kept for TTA inference + ensembling
ARCHS = E('ARCHS', 'wrn28_10,wrn16_10').split(',')
SEEDS = [int(s) for s in E('SEEDS', '2,3').split(',')]
BS = int(E('BS', '16' if SMOKE else '256'))
SYN = float(E('SYN', '0.5'))
LR = float(E('LR', '0.06'))
WD = float(E('WD', '5e-4'))
EMA_D = float(E('EMA', '0.9998'))
LS = float(E('LS', '0.05'))
NC_SMOKE = int(E('SMOKE_NC', '20'))
STEPS_SMOKE = int(E('SMOKE_STEPS', '6'))
TMP = '/tmp/c20' if not SMOKE else E('OUT', 'out/t20/smoke') + '/tmp'


# ---------------- WideResNet (pre-activation, CIFAR stem, no early downsampling) ----------------
class WBlock(nn.Module):
    def __init__(s, i, o, st, dp=0.0):
        super().__init__(); s.b1 = nn.BatchNorm2d(i); s.c1 = nn.Conv2d(i, o, 3, st, 1, bias=False); s.b2 = nn.BatchNorm2d(o)
        s.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); s.dp = dp
        s.sh = None if (st == 1 and i == o) else nn.Conv2d(i, o, 1, st, bias=False)
    def forward(s, x):
        a = F.relu(s.b1(x)); h = F.relu(s.b2(s.c1(a)))
        if s.dp: h = F.dropout(h, s.dp, s.training)
        return s.c2(h) + (x if s.sh is None else s.sh(a))


class WRN(nn.Module):
    def __init__(s, depth=28, k=10, nc=1025, dp=0.0):
        super().__init__(); n = (depth - 4) // 6; ws = [16, 16 * k, 32 * k, 64 * k]
        s.stem = nn.Conv2d(1, ws[0], 3, 1, 1, bias=False); L = []; i = ws[0]
        for g in range(3):
            for j in range(n): L.append(WBlock(i, ws[g + 1], 2 if (j == 0 and g > 0) else 1, dp)); i = ws[g + 1]
        s.L = nn.Sequential(*L); s.bo = nn.BatchNorm2d(i); s.fc = nn.Linear(i, nc)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(F.relu(s.bo(s.L(s.stem(x)))), 1).flatten(1))


def make_net(arch):
    d, k = arch[3:].split('_'); return WRN(int(d), int(k), nc=1025)


# ---------------- calibrated generator ----------------
class Gen:
    def __init__(s, masks_u8, gen_npz, dev, nc_limit=None):
        z = np.load(gen_npz); s.dev = dev
        st = torch.tensor(z['style'], device=dev)     # flip ang scale aniso shear tx ty blur fg bg sig eps sp
        vc = z['vc'].astype(np.int64); vv = z['vv'].astype(np.int64); vw = z['vw'].astype(np.float64)
        if nc_limit: m = vc < nc_limit; vc, vv, vw = vc[m], vv[m], vw[m]
        s.st = st; s.vc = torch.tensor(vc, device=dev); s.vv = torch.tensor(vv, device=dev); s.vw = torch.tensor(vw / vw.sum(), device=dev, dtype=torch.float32)
        s.M = torch.as_tensor(masks_u8).to(dev); s.kk = torch.arange(-6, 7, device=dev).float(); s.gi = torch.arange(32, device=dev)

    @torch.no_grad()
    def __call__(s, B):
        dev = s.dev; R = lambda *a: torch.rand(*(a or (B,)), device=dev); N = lambda *a: torch.randn(*(a or (B,)), device=dev)
        e = torch.multinomial(s.vw, B, replacement=True); y = s.vc[e]; vi = s.vv[e]
        p = s.st[torch.randint(0, len(s.st), (B,), device=dev)]
        fl = torch.where(R() < .5, -1., 1.)
        ang = (p[:, 1] * torch.where(R() < .5, -1., 1.) + 3 * N()) * math.pi / 180
        sc = p[:, 2] * torch.exp(0.03 * N()); an = p[:, 3] * torch.exp(0.02 * N()); sh = p[:, 4] * torch.where(R() < .5, -1., 1.)
        tx = (p[:, 5] + 0.7 * N()) * torch.where(R() < .5, -1., 1.); ty = p[:, 6] + 0.7 * N()
        bl = (p[:, 7] * torch.exp(0.08 * N())).clamp(0.2, 2.0)
        fg = p[:, 8] + 5 * N(); bg = (p[:, 9] + 4 * N()).clamp(max=254); sig = (p[:, 10] * torch.exp(0.08 * N())).clamp(4, 60)
        eps = p[:, 11] * float(E('EPSM', '0')); sp = (p[:, 12] * torch.exp(0.15 * N())).clamp(0, 0.06)
        c, sn = torch.cos(ang), torch.sin(ang); sx, sy = sc * an * fl, sc / an
        a11 = c * sx; a12 = c * sh * sy - sn * sy; a21 = sn * sx; a22 = sn * sh * sy + c * sy
        det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
        tnx, tny = tx * 2 / 32, ty * 2 / 32
        th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
        mk = s.M[vi].float()[:, None] / 255
        m = F.grid_sample(mk, F.affine_grid(th, (B, 1, 32, 32), align_corners=False), align_corners=False)
        k1 = torch.exp(-s.kk[None] ** 2 / (2 * bl[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
        m = F.pad(m.view(1, B, 32, 32), (6,) * 4, mode='replicate')
        m = F.conv2d(m, k1[:, None, None, :], groups=B); m = F.conv2d(m, k1[:, None, :, None], groups=B).view(B, 32, 32)
        mu = bg[:, None, None] + (fg - bg)[:, None, None] * m
        pd_ = F.pad(mu[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
        g2 = ((pd_[:, 1:-1, 2:] - pd_[:, 1:-1, :-2]) / 2) ** 2 + ((pd_[:, 2:, 1:-1] - pd_[:, :-2, 1:-1]) / 2) ** 2
        sd = torch.sqrt(sig[:, None, None] ** 2 + 0.0625 * g2)
        er = torch.zeros(B, 32, 32, dtype=torch.bool, device=dev); on = R() < 0.9
        for k in range(2):
            h = torch.randint(2, 10, (B,), device=dev); w = torch.randint(2, 10, (B,), device=dev)
            t0 = (R() * (33 - h)).long(); l0 = (R() * (33 - w)).long()
            rr = ((s.gi[None] >= t0[:, None]) & (s.gi[None] < (t0 + h)[:, None]))[:, :, None] & ((s.gi[None] >= l0[:, None]) & (s.gi[None] < (l0 + w)[:, None]))[:, None, :]
            er |= rr & on[:, None, None]; on = on & (R() < 0.5)
        mu = torch.where(er, bg[:, None, None], mu); sd = torch.where(er, sig[:, None, None].expand_as(sd), sd)
        x = mu + sd * N(B, 32, 32)
        x = torch.where(R(B, 32, 32) < eps[:, None, None], R(B, 32, 32) * 255, x)
        x = x.round().clamp(0, 255)
        u = R(B, 32, 32) < sp[:, None, None]
        x = torch.where(u, torch.where(R(B, 32, 32) < .5, torch.full_like(x, 245.), torch.full_like(x, 25.)), x)
        return x, y


# ---------------- real-image augmentation (mild: the real images already carry the corruption) ----------------
def _bg(x): return x.flatten(1).median(1).values[:, None, None, None]


def _sig(x):
    d = (x[..., :, 1:] - x[..., :, :-1]).flatten(1)
    return ((d - d.median(1, keepdim=True).values).abs().median(1).values * 1.4826 / math.sqrt(2))[:, None, None, None]


def warp_fill(x, th):
    g = F.affine_grid(th, x.shape, align_corners=False); bgv = _bg(x)
    y = F.grid_sample(x - bgv, g, align_corners=False, padding_mode='zeros') + bgv
    valid = F.grid_sample(torch.ones_like(x), g, align_corners=False, padding_mode='zeros')
    return y + (1 - valid) * torch.randn_like(x) * _sig(x)


def aug_real(xu8):
    dev = xu8.device; B = xu8.shape[0]; x = xu8.float()[:, None]
    R = lambda *a: torch.rand(*(a or (B,)), device=dev)
    big = R() < 0.15
    ang = torch.where(big, (R() - .5) * math.pi, (R() - .5) * 0.5); sc = 1 + (R() - .5) * 0.16
    tx = (R() - .5) * 0.2; ty = (R() - .5) * 0.2; fl = torch.where(R() < .5, -1., 1.)
    th = torch.zeros(B, 2, 3, device=dev)
    th[:, 0, 0] = torch.cos(ang) / sc * fl; th[:, 0, 1] = -torch.sin(ang) / sc; th[:, 1, 0] = torch.sin(ang) / sc * fl; th[:, 1, 1] = torch.cos(ang) / sc
    th[:, 0, 2] = tx; th[:, 1, 2] = ty
    sp = (xu8 == 25) | (xu8 == 245)
    warp = R() < 0.7
    xw = warp_fill(x, th); x = torch.where(warp[:, None, None, None] & ~sp[:, None], xw, x)
    # extra erasing (p .3), filled with bg + noise
    gi = torch.arange(32, device=dev).float(); on = R() < .3
    h = 2 + 7 * R(); w = 2 + 7 * R(); cy = 32 * R(); cx = 32 * R()
    m = ((gi[None, :, None] - cy[:, None, None]).abs() < h[:, None, None] / 2) & ((gi[None, None, :] - cx[:, None, None]).abs() < w[:, None, None] / 2)
    m = (m & on[:, None, None])[:, None]
    x = torch.where(m, _bg(x) + torch.randn_like(x) * _sig(x), x)
    return x.round().clamp(0, 255)[:, 0]


def norm(x): return ((x.float() / 255. - 0.7) / 0.25)[:, None].contiguous(memory_format=torch.channels_last)


VIEWS = [(0, 1), (12, 1), (-12, 1), (0, 0.92), (0, 1.08)]
SETS = {'id': [0], 'r12': [0, 1, 2], 'all5': [0, 1, 2, 3, 4]}


def view(x, deg, sc):
    if deg == 0 and sc == 1: return x
    B = x.shape[0]; th = torch.zeros(B, 2, 3, device=x.device); a = math.radians(deg); c, s_ = math.cos(a) / sc, math.sin(a) / sc
    th[:, 0, 0] = c; th[:, 0, 1] = -s_; th[:, 1, 0] = s_; th[:, 1, 1] = c
    return warp_fill(x, th)


def predict(net, X, dev, views, bs=1024):
    """X uint8 numpy (n,32,32) -> per-view list of (n,1025) float16 log-probs (each view averaged with its flip)."""
    net.eval(); out = [[] for _ in views]
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
        for k in range(0, len(X), bs):
            x = torch.as_tensor(np.asarray(X[k:k + bs])).to(dev).float()[:, None]
            for j, (d, s_) in enumerate(views):
                xv = view(x, d, s_)
                lp = sum(net(((v / 255. - 0.7) / 0.25).contiguous(memory_format=torch.channels_last)).float().log_softmax(1) for v in (xv, torch.flip(xv, [3]))) / 2
                out[j].append(lp.half().cpu())
    net.train(); return [torch.cat(o).numpy() for o in out]


def topk(Lp, k=32):
    I = np.argpartition(-Lp, k, 1)[:, :k]; V = np.take_along_axis(Lp, I, 1); o = np.argsort(-V, 1)
    return np.take_along_axis(I, o, 1).astype(np.int16), np.take_along_axis(V, o, 1).astype(np.float16)


# ---------------- data ----------------
_IDX = {}
def _ld(p):
    from PIL import Image
    return np.array(Image.open(_IDX[os.path.basename(p)]).convert('L'), dtype=np.uint8)


def prepare(t0):
    os.makedirs(TMP, exist_ok=True)
    if SMOKE:
        repo = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')); root = repo + '/data'
        pseudo_csv = repo + '/kaggle/pseudo_ds3/pseudo_labels.csv'; masks = repo + '/kaggle/tgpu/ds/masks.npz'; gen = repo + '/kaggle/synth_ds/gen.npz'
        arr = {}
        for part in ('train', 'test'):
            A = np.load(f'{root}/images/{part}_u8.npy', mmap_mode='r'); nm = open(f'{root}/images/{part}_names.txt').read().split()
            for i, n in enumerate(nm): arr[n] = (A, i)
        def load(names): return np.stack([arr[os.path.basename(p)][0][arr[os.path.basename(p)][1]] for p in names]) if len(names) else np.zeros((0, 32, 32), np.uint8)
    else:
        root = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv', recursive=True)][0]
        pseudo_csv = glob.glob('/kaggle/input/**/pseudo_labels.csv', recursive=True)[0]
        masks = glob.glob('/kaggle/input/**/masks.npz', recursive=True); gen = glob.glob('/kaggle/input/**/gen.npz', recursive=True)[0]
        masks = [m for m in masks if np.load(m)['masks'].shape[0] > 10000][0]
        print('inputs', root, pseudo_csv, masks, gen, flush=True)
        for dp, dn, fn in os.walk('/kaggle/input'):
            for f in fn:
                if f.endswith('.png'): _IDX.setdefault(f, os.path.join(dp, f))
        print('indexed pngs', len(_IDX), round(time.time() - t0), flush=True)
        from multiprocessing import Pool
        def load(names):
            with Pool(4) as pool: return np.stack(pool.map(_ld, names, chunksize=512))
    tr = pd.read_csv(root + '/train.csv'); te = pd.read_csv(root + '/test.csv')
    lab = tr.dropna(subset=['pokemon_id1'])
    im = pd.concat([lab[['noisy_image1', 'pokemon_id1']].set_axis(['i', 'c'], axis=1), lab[['noisy_image2', 'pokemon_id2']].set_axis(['i', 'c'], axis=1)]).drop_duplicates('i').reset_index(drop=True)
    im['c'] = im.c.astype(int) - 1
    allimg = pd.unique(pd.concat([tr.noisy_image1, tr.noisy_image2]))
    unl = np.array(sorted(set(allimg) - set(im.i))); tst = np.array(sorted(pd.unique(pd.concat([te.noisy_image1, te.noisy_image2]))))
    ps = pd.read_csv(pseudo_csv); ps = ps[ps.name.str.startswith('images/train/') & ps.name.isin(set(unl))].reset_index(drop=True)
    if SMOKE:
        im = im[im.c < NC_SMOKE].reset_index(drop=True); ps = ps[ps.label < NC_SMOKE].head(200); unl = unl[:300]; tst = tst[:300]
    XL = load(im.i.values); XP = load(ps.name.values); XU = load(unl); XT = load(tst)
    yL = im.c.values.astype(np.int64); yP = ps.label.values.astype(np.int64)
    nc = NC_SMOKE if SMOKE else 1025
    rng = np.random.RandomState(0)
    va = np.concatenate([rng.permutation(np.where(yL == c)[0])[:7] for c in range(nc)])
    trn = np.setdiff1d(np.arange(len(yL)), va)
    XA = np.concatenate([XL[trn], XP]); yA = np.concatenate([yL[trn], yP])
    np.save(TMP + '/XA.npy', XA); np.save(TMP + '/yA.npy', yA); np.save(TMP + '/XV.npy', XL[va]); np.save(TMP + '/yV.npy', yL[va])
    np.save(TMP + '/XU.npy', XU); np.save(TMP + '/XT.npy', XT)
    pd.Series(tst).to_csv('test_names.csv', index=False); pd.Series(unl).to_csv('unl_names.csv', index=False); np.save('val_y.npy', yL[va])
    json.dump(dict(masks=masks, gen=gen, nc=nc), open(TMP + '/paths.json', 'w'))
    print('data: train real', len(trn), 'pseudo', len(yP), 'val', len(va), 'unl', len(XU), 'test', len(XT), round(time.time() - t0), flush=True)


# ---------------- worker ----------------
def worker(g, t0):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(g)
    arch = ARCHS[g]; seed = SEEDS[g]; torch.manual_seed(seed); np.random.seed(seed)
    dev = 'cuda' if (not SMOKE and torch.cuda.is_available()) else 'cpu'
    if SMOKE: torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = True
    pr = lambda *a: print(f'[w{g}]', *a, flush=True)
    pj = json.load(open(TMP + '/paths.json'))
    XA = torch.as_tensor(np.load(TMP + '/XA.npy')).to(dev); yA = torch.as_tensor(np.load(TMP + '/yA.npy')).to(dev)
    XV = np.load(TMP + '/XV.npy'); yV = np.load(TMP + '/yV.npy')
    gen = Gen(np.load(pj['masks'])['masks'], pj['gen'], dev, nc_limit=pj['nc'] if SMOKE else None)
    net = make_net(arch).to(dev).to(memory_format=torch.channels_last)
    pr('device', dev, torch.cuda.get_device_name(0) if dev == 'cuda' else '', arch, 'params %.1fM' % (sum(p.numel() for p in net.parameters()) / 1e6), 'bs', BS, 'lr', LR)
    if not SMOKE:
        ck = [f for f in glob.glob('/kaggle/input/**/w%d_raw.pt' % g, recursive=True)]; pr('init from', ck)
        net.load_state_dict(torch.load(ck[0], map_location=dev))
    ema = copy.deepcopy(net).eval()
    for p_ in ema.parameters(): p_.requires_grad_(False)
    decay, no_decay = [], []
    for n_, p_ in net.named_parameters(): (no_decay if p_.ndim <= 1 else decay).append(p_)
    opt = torch.optim.SGD([dict(params=decay, weight_decay=WD), dict(params=no_decay, weight_decay=0)], lr=LR, momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler('cuda', enabled=dev == 'cuda')
    e_p = list(ema.parameters()); n_p = list(net.parameters()); fb = list(zip(ema.buffers(), net.buffers()))
    BSY = int(round(BS * SYN)); BR = BS - BSY; nA = len(yA)
    t_end = t0 + BUDGET - RESERVE; t_tr0 = time.time(); step = 0; seen = 0; last_log = time.time(); last_ck = time.time()
    perm = torch.randperm(nA, device=dev); pos = 0
    while True:
        now = time.time(); p = min(1.0, (now - t_tr0) / max(1.0, t_end - t_tr0)) if not SMOKE else step / STEPS_SMOKE
        if p >= 1: break
        lr = LR * (p / 0.02 if p < 0.02 else 0.5 * (1 + math.cos(math.pi * (p - 0.02) / 0.98)))
        for gr in opt.param_groups: gr['lr'] = lr
        if pos + BR > nA: perm = torch.randperm(nA, device=dev); pos = 0
        q = perm[pos:pos + BR]; pos += BR
        xr = aug_real(XA[q]); yr = yA[q]
        xs, ys = gen(BSY)
        x = norm(torch.cat([xr, xs])); y = torch.cat([yr, ys])
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev == 'cuda'):
            out = net(x); loss = F.cross_entropy(out.float(), y, label_smoothing=LS)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        d = EMA_D
        with torch.no_grad():
            torch._foreach_lerp_(e_p, n_p, 1 - d)
            for eb, nb in fb:
                if eb.is_floating_point(): eb.lerp_(nb, 1 - d)
                else: eb.copy_(nb)
        step += 1; seen += BS
        if step == 50 and dev == 'cuda': torch.cuda.synchronize(); t50 = time.time()
        if step == 550 and dev == 'cuda': torch.cuda.synchronize(); pr('throughput %.0f img/s (%d real + %d syn per step)' % (500 * BS / (time.time() - t50), BR, BSY))
        if time.time() - last_log > 1800 or (SMOKE and step % 100 == 0):
            last_log = time.time()
            with torch.no_grad():
                ar = (out[:BR].argmax(1) == yr).float().mean().item(); as_ = (out[BR:].argmax(1) == ys).float().mean().item()
            pv = predict(ema, XV, dev, [(0, 1)])[0]
            pr(f'step {step} p {p:.3f} lr {lr:.4f} loss {loss.item():.3f} batch acc real {ar:.3f} syn {as_:.3f} val ema {(pv.argmax(1) == yV).mean():.4f} '
               f'nll {-pv.astype(np.float32)[np.arange(len(yV)), yV].mean():.4f} seen {seen / 1e6:.1f}M t {time.time() - t0:.0f}')
        if time.time() - last_ck > 3 * 3600 and not SMOKE:
            last_ck = time.time(); torch.save(ema.state_dict(), f'w{g}_ema.pt')
    pr('training done', step, 'steps', seen / 1e6, 'M images', round(time.time() - t0))
    torch.save(ema.state_dict(), f'w{g}_ema.pt'); torch.save(net.state_dict(), f'w{g}_raw.pt')
    # TTA set on val (EMA vs raw)
    res = []; PV = {}
    for wn, m_ in (('ema', ema), ('raw', net)):
        PV[wn] = predict(m_, XV, dev, VIEWS)
        for sn, vs in SETS.items():
            lp = torch.as_tensor(sum(PV[wn][j].astype(np.float32) for j in vs) / len(vs)).log_softmax(1).numpy()
            acc = (lp.argmax(1) == yV).mean(); nll = -lp[np.arange(len(yV)), yV].mean(); res.append((acc, -nll, wn, sn))
            pr(f'val {wn} {sn}: acc {acc:.4f} nll {nll:.4f}')
    acc, _, wn, sn = max(res); vs = SETS[sn]; best = ema if wn == 'ema' else net; pr('BEST', wn, sn, acc)
    lp = torch.as_tensor(sum(PV[wn][j].astype(np.float32) for j in vs) / len(vs)).log_softmax(1).numpy(); np.save(f'w{g}_val_logp.npy', lp.astype(np.float16))
    for nm in ('test', 'unl'):
        X = np.load(TMP + f'/X{nm[0].upper()}.npy', mmap_mode='r')
        mm = np.lib.format.open_memmap(TMP + f'/w{g}_{nm}_lp.npy', mode='w+', dtype=np.float16, shape=(len(X), 1025))
        for k in range(0, len(X), 16384):
            pv = predict(best, X[k:k + 16384], dev, [VIEWS[j] for j in vs])
            mm[k:k + 16384] = torch.as_tensor(sum(v.astype(np.float32) for v in pv) / len(pv)).log_softmax(1).numpy().astype(np.float16)
        mm.flush(); I, V = topk(np.asarray(mm, np.float32)); np.savez_compressed(f'w{g}_{nm}_top32.npz', idx=I, logp=V)
        pr('wrote', nm, I.shape, round(time.time() - t0))
    pr('WORKER_DONE', round(time.time() - t0))


def safe_worker(g, t0):
    try: worker(g, t0)
    except Exception:
        import traceback; traceback.print_exc(); sys.stdout.flush(); raise


def ensemble(gs):
    for nm in ('test', 'unl'):
        A = [np.load(TMP + f'/w{g}_{nm}_lp.npy', mmap_mode='r') for g in gs]; n = len(A[0]); I = np.zeros((n, 32), np.int16); V = np.zeros((n, 32), np.float16)
        for k in range(0, n, 20000):
            P_ = sum(np.exp(a[k:k + 20000].astype(np.float32)) for a in A) / len(A); L = np.log(np.maximum(P_, 1e-30))
            I[k:k + 20000], V[k:k + 20000] = topk(L)
        np.savez_compressed(f'ens_{nm}_top32.npz', idx=I, logp=V); print('ensemble', nm, flush=True)
    yv = np.load('val_y.npy'); P_ = sum(np.exp(np.load(f'w{g}_val_logp.npy').astype(np.float32)) for g in gs) / len(gs)
    print('ENS val acc %.4f nll %.4f' % ((P_.argmax(1) == yv).mean(), -np.log(P_[np.arange(len(yv)), yv]).mean()), flush=True)


def main():
    t0 = time.time()
    if SMOKE: od = E('OUT', 'out/t20/smoke'); os.makedirs(od, exist_ok=True); os.chdir(od)
    prepare(t0)
    if SMOKE and E('GEN_DUMP', '0') == '1':
        pj = json.load(open(TMP + '/paths.json')); gen = Gen(np.load(pj['masks'])['masks'], pj['gen'], 'cpu')
        torch.manual_seed(0); x, y = gen(int(E('NDUMP', '4000'))); np.savez_compressed('gen_dump.npz', x=x.numpy().astype(np.uint8), y=y.numpy()); print('dumped'); return
    ng = 1 if SMOKE else 2
    import multiprocessing as mp
    ctx = mp.get_context('fork'); ps = [ctx.Process(target=safe_worker, args=(g, t0)) for g in range(ng)]
    for p in ps: p.start()
    for p in ps: p.join()
    ok = [g for g in range(ng) if os.path.exists(f'w{g}_val_logp.npy')]; print('workers done', ok, [p.exitcode for p in ps], flush=True)
    if ok: ensemble(ok)
    print('ALL_DONE', round(time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
