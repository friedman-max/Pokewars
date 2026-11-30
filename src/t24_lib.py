"""t24 verification-net core (numpy / torch / pandas only; inlined into kaggle/vnet24/kernel.py by kaggle/vnet24/build.sh).
render = t17_resid.render (a2 renderer at a fitted pose); inputs -> 3 channels (z, mask, valid); Net; listwise training; TTA predict."""
import time, math, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
_M = {}


def set_masks(M): _M['M'] = torch.as_tensor(M, dtype=torch.uint8).to(DEV)


def masks(): return _M['M']


def render(M, df):
    b = len(df); dev = M.device; g = lambda k: torch.tensor(df[k].values, dtype=torch.float32, device=dev)
    mk = M[torch.tensor(df['v'].values, device=dev)].float()[:, None] / 255
    ang = g('ang') * math.pi / 180; s = g('scale'); an = g('aniso'); shr = g('shear'); fl = g('flip')
    c, sn = torch.cos(ang), torch.sin(ang); sx, sy = s * an * fl, s / an
    a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
    det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
    tnx, tny = g('tx') * 2 / 32, g('ty') * 2 / 32
    th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
    m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32, 32), align_corners=False), align_corners=False)
    KR = 5; kk = torch.arange(-KR, KR + 1, device=dev).float(); bs = g('blur').clamp(0.2, 1.8)
    k1 = torch.exp(-kk[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
    m = F.pad(m.view(1, b, 32, 32), (KR,) * 4, mode='replicate')
    m = F.conv2d(m, k1[:, None, None, :], groups=b); m = F.conv2d(m, k1[:, None, :, None], groups=b)
    return m.view(b, 32, 32)


def inputs(x, df):
    """x (n,32,32) float tensor of the rows' images; df rows with pose -> (n,3,32,32) float32."""
    m = render(masks(), df); valid = ~((x == 25) | (x == 245)); vf = valid.float()
    n = vf.sum((1, 2)); sm = (m * vf).sum((1, 2)); smm = (m * m * vf).sum((1, 2)); sx = (x * vf).sum((1, 2)); smx = (m * x * vf).sum((1, 2))
    det = n * smm - sm * sm; dlt = (n * smx - sm * sx) / det.clamp(min=1e-6); bg = (sx - dlt * sm) / n
    dlt = torch.where(dlt > -20, torch.full_like(dlt, -20.0), dlt)
    z = ((x - bg[:, None, None]) / dlt[:, None, None]).clamp(-1.5, 2.5); z = torch.where(valid, z, torch.full_like(z, 0.5))
    return torch.stack([z, m, vf], 1)


class Net(nn.Module):
    def __init__(s, w=32):
        super().__init__()
        def blk(a, b): return [nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        s.f = nn.Sequential(*blk(3, w), *blk(w, w), nn.MaxPool2d(2), *blk(w, 2 * w), *blk(2 * w, 2 * w), nn.MaxPool2d(2),
                            *blk(2 * w, 4 * w), *blk(4 * w, 4 * w))
        s.h = nn.Sequential(nn.Linear(8 * w, 64), nn.ReLU(inplace=True), nn.Linear(64, 1))

    def forward(s, x):
        h = s.f(x); return s.h(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))[:, 0]


def aug(x, k):
    if k & 1: x = x.flip(3)
    if k & 2: x = x.flip(2)
    if k & 4: x = x.transpose(2, 3)
    return x


def build_inputs(X, rows, chunk=8192, out_dev=None):
    """X (n_img,32,32) uint8 numpy; rows DataFrame with column 'li' (index into X) + pose -> float16 tensor (n,3,32,32) on out_dev."""
    out = []; xs = torch.tensor(X.astype(np.float32), device=DEV)
    for a in range(0, len(rows), chunk):
        d = rows.iloc[a:a + chunk]; out.append(inputs(xs[torch.tensor(d['li'].values, device=DEV)], d).half().to(out_dev or DEV))
    return torch.cat(out)


def train_net(Xin, grp, y, tr_g, va_g, epochs, seed=0, w=32, lr=2e-3, bimg=64, log=print):
    """listwise training. Xin (n,3,32,32) f16; grp (n,) group id (image); y (n,) 1 = truth. tr_g / va_g group ids."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed); net = Net(w).to(DEV); opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    o = np.argsort(grp, kind='stable'); gs = grp[o]; st = np.r_[0, np.where(np.diff(gs) != 0)[0] + 1]; en = np.r_[st[1:], len(gs)]
    G = {int(g): o[a:b] for g, a, b in zip(gs[st], st, en)}
    tr_g = np.array([g for g in tr_g if int(g) in G and y[G[int(g)]].sum() == 1]); nb = int(np.ceil(len(tr_g) / bimg))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * nb, pct_start=0.15)
    for ep in range(epochs):
        net.train(); perm = rng.permutation(tr_g); t0 = time.time(); tl = 0
        for b in range(nb):
            gb = perm[b * bimg:(b + 1) * bimg]; idx = np.concatenate([G[int(g)] for g in gb]); seg = np.repeat(np.arange(len(gb)), [len(G[int(g)]) for g in gb])
            xb = aug(Xin[torch.tensor(idx, device=Xin.device)].to(DEV).float(), int(rng.integers(8))); s = net(xb)
            segt = torch.tensor(seg, device=DEV); mx = torch.full((len(gb),), -1e9, device=DEV).scatter_reduce(0, segt, s.detach(), 'amax')
            lse = torch.zeros(len(gb), device=DEV).index_add(0, segt, torch.exp(s - mx[segt])).log() + mx
            loss = (lse - s[torch.tensor(y[idx] == 1, device=DEV)]).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
        msg = f'ep {ep} loss {tl / nb:.4f} {time.time() - t0:.0f}s'
        if va_g is not None and len(va_g):
            vi = np.concatenate([G[int(g)] for g in va_g if int(g) in G]); sv = predict(net, Xin[torch.tensor(vi, device=Xin.device)])
            msg += ' | ' + metrics(sv, grp[vi], y[vi])
        log(msg)
    return net


@torch.no_grad()
def predict(net, Xin, bs=4096, tta=True):
    net.eval(); out = []
    for a in range(0, len(Xin), bs):
        xb = Xin[a:a + bs].to(DEV).float(); out.append(torch.stack([net(aug(xb, k)) for k in (range(8) if tta else [0])]).mean(0).cpu())
    return torch.cat(out).numpy()


def metrics(s, grp, y, base=None):
    """within-group top-1 accuracy of score s (and base), pairwise truth-vs-best-negative win rate."""
    df = pd.DataFrame(dict(g=grp, s=s, y=y));
    if base is not None: df['b'] = base
    df = df[df.groupby('g').y.transform('sum') == 1]
    r = []
    for c in ['s'] + (['b'] if base is not None else []):
        top = df.loc[df.groupby('g')[c].idxmax()]; r.append(f'{c} top1 {top.y.mean():.4f}')
    return ' '.join(r) + f' (n {df.g.nunique()})'


