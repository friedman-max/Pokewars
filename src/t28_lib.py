"""t28 specialist library (no repo imports; inlined into kaggle/spec28/kernel.py by kaggle/spec28/build.sh):
calibrated synthetic generator restricted to a class subset, small CNN, flip-TTA scoring."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F


# ---------------- generator (= kaggle/cnn20/kernel.py Gen, restricted to a class subset, uniform over classes) ----------------
class Gen:
    def __init__(s, masks_u8, gen_npz, cls, dev='cpu'):
        z = np.load(gen_npz); s.dev = dev
        vc = z['vc'].astype(np.int64); vv = z['vv'].astype(np.int64); vw = z['vw'].astype(np.float64)
        pos = {c: i for i, c in enumerate(cls)}; m = np.isin(vc, cls); vc, vv, vw = vc[m], vv[m], vw[m]
        for c in cls: vw[vc == c] /= vw[vc == c].sum()          # P(variant | class), classes uniform
        s.st = torch.tensor(z['style'], device=dev)
        s.vc = torch.tensor([pos[c] for c in vc], device=dev); uv, inv = np.unique(vv, return_inverse=True)
        s.vv = torch.tensor(inv, device=dev); s.vw = torch.tensor(vw / vw.sum(), device=dev, dtype=torch.float32)
        s.M = torch.as_tensor(masks_u8[uv]).to(dev); s.kk = torch.arange(-6, 7, device=dev).float(); s.gi = torch.arange(32, device=dev)

    @torch.no_grad()
    def __call__(s, B, ret_style=False):
        dev = s.dev; R = lambda *a: torch.rand(*(a or (B,)), device=dev); N = lambda *a: torch.randn(*(a or (B,)), device=dev)
        e = torch.multinomial(s.vw, B, replacement=True); y = s.vc[e]; vi = s.vv[e]
        p = s.st[torch.randint(0, len(s.st), (B,), device=dev)]
        fl = torch.where(R() < .5, -1., 1.)
        ang = (p[:, 1] * torch.where(R() < .5, -1., 1.) + 3 * N()) * math.pi / 180
        sc = p[:, 2] * torch.exp(0.03 * N()); an = p[:, 3] * torch.exp(0.02 * N()); sh = p[:, 4] * torch.where(R() < .5, -1., 1.)
        tx = (p[:, 5] + 0.7 * N()) * torch.where(R() < .5, -1., 1.); ty = p[:, 6] + 0.7 * N()
        bl = (p[:, 7] * torch.exp(0.08 * N())).clamp(0.2, 2.0)
        fg = p[:, 8] + 5 * N(); bg = (p[:, 9] + 4 * N()).clamp(max=254); sig = (p[:, 10] * torch.exp(0.08 * N())).clamp(4, 60)
        sp = (p[:, 12] * torch.exp(0.15 * N())).clamp(0, 0.06)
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
        x = (mu + sd * N(B, 32, 32)).round().clamp(0, 255)
        u = R(B, 32, 32) < sp[:, None, None]
        x = torch.where(u, torch.where(R(B, 32, 32) < .5, torch.full_like(x, 245.), torch.full_like(x, 25.)), x)
        return x, y


# ---------------- net ----------------
def cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    def __init__(s, nc, w=32):
        super().__init__()
        s.f = nn.Sequential(cbr(1, w), cbr(w, w), nn.MaxPool2d(2), cbr(w, 2 * w), cbr(2 * w, 2 * w), nn.MaxPool2d(2),
                            cbr(2 * w, 4 * w), cbr(4 * w, 4 * w), nn.MaxPool2d(2), cbr(4 * w, 8 * w))
        s.fc = nn.Linear(8 * w, nc)
    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(s.f(x), 1).flatten(1))


def norm(x): return ((x.float() / 255. - 0.7) / 0.25)[:, None]


def tta(net, X, bs=2048, dev='cpu'):
    """horizontal-flip TTA (the generator flips; rotations stay within +-90, so no rot90 views): mean log-softmax."""
    net.eval(); out = []
    with torch.no_grad():
        for k in range(0, len(X), bs):
            x = norm(torch.as_tensor(np.asarray(X[k:k + bs])).to(dev)).contiguous(memory_format=torch.channels_last)
            acc = net(x).float().log_softmax(1) + net(torch.flip(x, [3])).float().log_softmax(1)
            out.append((acc / 2).cpu().numpy())
    net.train(); return np.concatenate(out)


