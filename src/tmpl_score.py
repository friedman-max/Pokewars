"""Generative template likelihood for top-K candidate classes of each image.
Stage 1 (coarse): exhaustive NCC (= Gaussian profile likelihood with closed-form fg/bg) at 16x16 resolution over
  flip x rotation (-60..60 step 6) x scale (0.65..1.4, 12 geometric steps) x shift (+-6 px, step 2) for every sprite
  variant of each candidate class; salt/pepper pixels imputed by a 3x3 median of the other pixels.
Stage 2 (refine): for the best R starts of each (image, class), gradient refinement at 32x32 of the full corruption
  model: affine (rotation, scale, anisotropy, shear, shift; flip fixed), blur sigma, fg/bg levels, Gaussian noise sigma
  and an outlier fraction eps (Gaussian + uniform mixture absorbs random erasing), clipped pixels (0/255) as censored,
  salt/pepper pixels (exactly 25/245) excluded, soft priors on the pose ranges. Score = max over starts of log-lik.
"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import math, time, numpy as np, torch, torch.nn.functional as F
from scipy.ndimage import generic_filter
torch.set_num_threads(int(os.environ.get('NT', '2')))

ANG = np.arange(-60, 61, 6.0); SC = 0.65 * (1.4 / 0.65) ** (np.arange(12) / 11)
POSES = [(fl, a, s) for fl in (1.0, -1.0) for a in ANG for s in SC]
NSH = 7; CAN = 44   # 7x7 shift windows (step 2 px at 32 res) on a 44-px canvas


def fwd_inv(fl, ang, s, an=1.0, sh=0.0):
    """Inverse of the forward template->image linear map A = R(ang) @ [[1, sh],[0, 1]] @ diag(s*an*fl, s/an)."""
    r = np.deg2rad(ang); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    A = R @ np.array([[1, sh], [0, 1]]) @ np.diag([s * an * fl, s / an]); return np.linalg.inv(A)


TH44 = torch.tensor(np.array([np.c_[fwd_inv(fl, a, s) * (CAN / 32), np.zeros(2)] for fl, a, s in POSES]), dtype=torch.float32)
G44 = F.affine_grid(TH44, (len(POSES), 1, CAN, CAN), align_corners=False)


def gk(sig):
    k = torch.arange(-2, 3).float(); k1 = torch.exp(-k ** 2 / (2 * sig ** 2)); k1 /= k1.sum(); return (k1[:, None] * k1[None])[None, None]
K06 = gk(0.6)


def render_coarse(mask96):
    """(Np*49, 256) centred, unit-norm templates (16x16) for one variant; row = pose*49 + i*7 + j."""
    m = F.grid_sample(mask96[None, None].expand(len(POSES), 1, 96, 96), G44, align_corners=False)
    m = F.conv2d(F.pad(m, (2, 2, 2, 2), mode='replicate'), K06)
    m = F.avg_pool2d(m, 2)                                     # Np,1,22,22
    u = F.unfold(m, 16)                                        # Np,256,49
    t = u.permute(0, 2, 1).reshape(-1, 256)
    t = t - t.mean(1, keepdim=True); return t / (t.norm(dim=1, keepdim=True) + 1e-6)


def decode(row):
    p, w = divmod(int(row), NSH * NSH); i, j = divmod(w, NSH); fl, a, s = POSES[p]
    return fl, a, s, 6 - 2 * j, 6 - 2 * i                       # tx, ty in output px


def prep(X):
    """Images (n,32,32) uint8 -> imputed float (n,32,32), valid mask (not salt/pepper)."""
    X = X.astype(np.float32); sp = (X == 25) | (X == 245); Xi = X.copy()
    for n in range(len(X)):
        if not sp[n].any(): continue
        a = np.where(sp[n], np.nan, X[n]); pad = np.pad(a, 1, constant_values=np.nan)
        win = np.stack([pad[dy:dy + 32, dx:dx + 32] for dy in range(3) for dx in range(3)])
        med = np.nanmedian(win, 0); med = np.where(np.isnan(med), np.nanmedian(a), med)
        Xi[n][sp[n]] = med[sp[n]]
    return Xi, ~sp


def coarse(Xi, pairs, cls_var, masks, R=4, log=True):
    """pairs: (Q,2) array of (image idx, class). Returns rho (Q,) best coarse correlation and starts (Q,R,6)
    [variant, fl, ang, s, tx, ty] (rows with fewer starts padded by repeating)."""
    x = F.avg_pool2d(torch.tensor(255 - Xi)[:, None], 2)[:, 0].reshape(len(Xi), 256)
    x = x - x.mean(1, keepdim=True); x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
    # expand to (pair, variant)
    pv = [(q, v) for q, (n, c) in enumerate(pairs) for v in cls_var[c]]
    pv = np.array(pv); order = np.argsort(pv[:, 1], kind='stable'); pv = pv[order]
    best = np.full((len(pv), 2), -2.0, np.float32); brow = np.zeros((len(pv), 2), np.int64)
    vs, st = np.unique(pv[:, 1], return_index=True); st = list(st) + [len(pv)]
    t0 = time.time()
    with torch.no_grad():
        for k, v in enumerate(vs):
            sl = slice(st[k], st[k + 1]); T = render_coarse(torch.tensor(masks[v], dtype=torch.float32) / 255)
            r = x[pairs[pv[sl, 0], 0]] @ T.T                    # (b, Np*49)
            rp, ra = r.view(len(r), len(POSES), NSH * NSH).max(2)          # best shift per pose
            tv, ti = rp.topk(2, 1)                                          # 2 best poses
            best[sl] = tv.numpy(); brow[sl] = (ti * NSH * NSH + ra.gather(1, ti)).numpy()
            if log and k % 500 == 0: print(f'  coarse variant {k}/{len(vs)} {time.time() - t0:.0f}s', flush=True)
    rho = np.full(len(pairs), -2.0, np.float32); starts = [[] for _ in range(len(pairs))]
    for (q, v), b, r in zip(pv, best, brow):
        rho[q] = max(rho[q], b[0]); starts[q] += [(b[0], v, r[0]), (b[1], v, r[1])]
    S = np.zeros((len(pairs), R, 6), np.float32)
    for q in range(len(pairs)):
        s = sorted(starts[q], key=lambda z: -z[0])[:R]; s = s + [s[0]] * (R - len(s))
        S[q] = [(v,) + decode(r) for _, v, r in s]
    return rho, S


LOG2PI = math.log(2 * math.pi)


def refine(X, img_idx, S, masks, steps=120, chunk=2048, prior=1.0, log=True, ret_mu=False):
    """X: raw uint8 images; img_idx (B,) image of each start; S (B,6) starts. Returns loglik (B,) and params."""
    out = np.zeros(len(S), np.float32); M = torch.tensor(masks, dtype=torch.uint8); MU = np.zeros((len(S), 32, 32), np.float32) if ret_mu else None
    xs = torch.tensor(X.astype(np.float32)); t0 = time.time()
    for s0 in range(0, len(S), chunk):
        sl = slice(s0, min(len(S), s0 + chunk)); b = sl.stop - sl.start
        st = torch.tensor(S[sl]); x = xs[img_idx[sl]]
        valid = ~((x == 25) | (x == 245)); hi = x >= 255; lo = x <= 0; mid = valid & ~hi & ~lo
        mk = M[st[:, 0].long()].float()[:, None] / 255
        fl = st[:, 1]
        ang = (st[:, 2] * math.pi / 180).clone().requires_grad_(True)
        ls = torch.log(st[:, 3]).clone().requires_grad_(True)
        lan = torch.zeros(b, requires_grad=True); shr = torch.zeros(b, requires_grad=True)
        tx = st[:, 4].clone().requires_grad_(True); ty = st[:, 5].clone().requires_grad_(True)
        bl = torch.full((b,), 0.6, requires_grad=True)
        # init levels from quantiles
        xv = torch.where(mid, x, torch.nan).view(b, -1)
        fg = torch.nanquantile(xv, 0.15, dim=1).clone().requires_grad_(True); bg = torch.nanquantile(xv, 0.75, dim=1).clone().requires_grad_(True)
        lsig = torch.full((b,), math.log(25.0), requires_grad=True); leps = torch.full((b,), -3.0, requires_grad=True)
        kk = torch.arange(-2, 3).float()

        def model():
            s = torch.exp(ls); an = torch.exp(lan); c, sn = torch.cos(ang), torch.sin(ang)
            sx, sy = s * an * fl, s / an
            a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
            det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
            tnx, tny = tx * 2 / 32, ty * 2 / 32
            th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
            m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32, 32), align_corners=False), align_corners=False)
            bs = bl.clamp(0.25, 1.2); k1 = torch.exp(-kk[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
            ker = (k1[:, :, None] * k1[:, None, :])[:, None]
            m = F.conv2d(F.pad(m.view(1, b, 32, 32), (2, 2, 2, 2), mode='replicate'), ker, groups=b).view(b, 32, 32)
            return bg[:, None, None] + (fg - bg)[:, None, None] * m

        def nll():
            mu = model(); sig = torch.exp(lsig)[:, None, None]; eps = torch.sigmoid(leps)[:, None, None]
            z = (x - mu) / sig
            lg = -0.5 * z ** 2 - torch.log(sig) - 0.5 * LOG2PI
            lhi = torch.special.log_ndtr((mu - 254.5) / sig); llo = torch.special.log_ndtr((0.5 - mu) / sig)
            lin = torch.where(hi, lhi, torch.where(lo, llo, lg))
            lu = torch.where(hi | lo, torch.log(eps * 0.05), torch.log(eps / 256.0)).expand_as(lin) if False else torch.log(eps / 256.0).expand_as(lin)
            ll = torch.logaddexp(torch.log1p(-eps) + lin, lu)
            ll = (ll * valid).sum((1, 2))
            # soft pose priors (in nats), ranges from the inferred corruption model
            deg = ang.abs() * 180 / math.pi; s = torch.exp(ls)
            pen = (F.relu(deg - 32) / 8) ** 2 * 0.5 + (F.relu(deg - 62) / 3) ** 2 \
                + (F.relu(math.log(0.62) - ls) / 0.05) ** 2 + (F.relu(ls - math.log(1.45)) / 0.05) ** 2 \
                + (lan / 0.06) ** 2 * 0.5 + (shr / 0.1) ** 2 * 0.5 + (F.relu(tx.abs() - 6) / 1.5) ** 2 + (F.relu(ty.abs() - 6) / 1.5) ** 2 \
                + (F.relu(-leps - 0.0) * 0) + (F.relu(0.25 - bl) / 0.1) ** 2 + (F.relu(bl - 1.0) / 0.1) ** 2
            return -ll, pen
        groups = [dict(params=[ang, lan, shr], lr=0.02), dict(params=[ls], lr=0.01), dict(params=[tx, ty], lr=0.15),
                  dict(params=[bl], lr=0.03), dict(params=[fg, bg], lr=2.0), dict(params=[lsig, leps], lr=0.05)]
        opt = torch.optim.Adam(groups)
        for it in range(steps):
            if it == steps * 2 // 3:
                for g in opt.param_groups: g['lr'] *= 0.3
            nl, pen = nll(); loss = (nl + prior * pen).sum() / 100
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            nl, pen = nll(); out[sl] = (-nl - prior * pen).numpy()
            if ret_mu: MU[sl] = model().numpy()
        if log: print(f'  refine {sl.stop}/{len(S)} {time.time() - t0:.0f}s', flush=True)
    return (out, MU) if ret_mu else out
