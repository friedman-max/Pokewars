"""tgpu: device-agnostic (CPU / CUDA) port of the template re-ranker fit, batched over rows = (image, candidate, start).
Self-contained (numpy + torch only) so that the Kaggle kernel can inline it (kaggle/tgpu/build.sh).
  refine_t(X, img_idx, S, masks, dev, **cfg)  = tmpl7_lib.refine7 (and tmpl6_lib.refine6 for ssw = 0, ab = 0):
      edge-jitter variance, in-fit erasure marginal (non-double-counting 2-rect term), optional spike-and-slab shear
      prior, optional one-sided blur prior. Returns ll (fit log-lik - prior penalty), PAR (incl. 'erase').
  coarse_t(Xi, pairs, cls_var, masks, dev, R, per_var, can, nsh, half) = tmpl4_score.coarse4 (+-90 deg grid) on a device.
  CFG: 'a2' (= tmpl6 cfg a2), 's' (= tmpl7 cfg s), 'p2' (= tmpl8 cfg p2: antialiased renderer q=2 + box prefilter), 'p4' (q=4).
Same parametrisation, optimiser, schedule and initialisation as the CPU code; differences are float rounding only."""
import math, numpy as np, torch, torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)
WIDE = dict(degmax=90, deghard=95, tmax=9, bmax=1.6, shw=0.15)
EHW = [(h, w) for h in range(2, 10) for w in range(2, 10)]
EKW = dict(pe=0.9, pe2=0.5, hw=EHW, logw=np.zeros(len(EHW)), pad=0)
HW32 = [(h, w) for h in (3, 5, 7, 9) for w in (2, 4, 6, 8)] + [(h, w) for h in (2, 4, 6, 8) for w in (3, 5, 7, 9)]
F32 = dict(EKW, hw=HW32, logw=np.zeros(len(HW32)))
A2 = dict(kap=0.25, fkw=dict(F32, two='excl'))
CFG = {'a2': A2, 's': dict(A2, ssw=0.02, ssp=0.78, ssa=0.3), 'p2': dict(A2, q=2, pf=1), 'p4': dict(A2, q=4, pf=1)}


def grad2(mu):
    p = F.pad(mu[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
    gx = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / 2; gy = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) / 2
    return gx ** 2 + gy ** 2


def pll_map(x, m, sd, eps, hi, lo, valid):
    z = (x - m) / sd
    lg = -0.5 * z ** 2 - torch.log(sd) - 0.5 * LOG2PI
    lhi = torch.special.log_ndtr((m - 254.5) / sd); llo = torch.special.log_ndtr((0.5 - m) / sd)
    lin = torch.where(hi, lhi, torch.where(lo, llo, lg)); e = eps[:, None, None]
    return torch.logaddexp(torch.log1p(-e) + lin, torch.log(e / 256.0).expand_as(lin)) * valid


def rect_lme2(g, hw, logw):
    dev = g.device
    I = F.pad(g.cumsum(1).cumsum(2), (1, 0, 1, 0)); lse = []; bv = []; bi = []
    for h, w in hw:
        s = (I[:, h:, w:] - I[:, :-h, w:] - I[:, h:, :-w] + I[:, :-h, :-w]).reshape(len(g), -1)
        lse.append(torch.logsumexp(s, 1) - math.log(s.shape[1]))
        with torch.no_grad(): v, i = s.max(1); bv.append(v); bi.append(i)
    lw = torch.tensor(logw, dtype=torch.float32, device=dev); lw = lw - torch.logsumexp(lw, 0)
    with torch.no_grad():
        k = torch.stack(bv, 1).argmax(1); ii = torch.stack(bi, 1).gather(1, k[:, None])[:, 0]
        H = torch.tensor([h for h, w in hw], device=dev)[k]; W = torch.tensor([w for h, w in hw], device=dev)[k]
        top = ii // (33 - W); left = ii % (33 - W)
    return torch.logsumexp(torch.stack(lse, 1) + lw[None], 1), (H, W, top, left)


def emarg6(x, mu, sdmap, bg, sig, eps, hi, lo, valid, pe, pe2, hw, logw, pad=0, two='excl'):
    dev = x.device
    sb = sig[:, None, None].expand_as(mu)
    g = pll_map(x, bg[:, None, None].expand_as(mu), sb, eps, hi, lo, valid) - pll_map(x, mu, sdmap, eps, hi, lo, valid)
    lm, (H, W, t0, l0) = rect_lme2(g, hw, logw)
    if two == 'excl' and pe2 > 0:
        ar = torch.arange(32, device=dev)
        R = ((ar[None] >= t0[:, None]) & (ar[None] < (t0 + H)[:, None]))[:, :, None] & ((ar[None] >= l0[:, None]) & (ar[None] < (l0 + W)[:, None]))[:, None, :]
        lm2 = rect_lme2(g * (~R).float(), hw, logw)[0]; tw = math.log(pe2) + lm + lm2
    else: tw = math.log(pe2) + 2 * lm if pe2 > 0 else torch.full_like(lm, -1e9)
    one = math.log1p(-pe2) + lm
    base = torch.tensor(math.log(1 - pe) if pe < 1 else -1e9, device=dev)
    return torch.logaddexp(base, math.log(pe) + torch.logaddexp(one, tw))


def ss_pen(shr, ssw, ssp, ssa):
    lsp = math.log(ssp) - 0.5 * (shr / ssw) ** 2 - math.log(ssw * math.sqrt(2 * math.pi))
    tau = 0.02
    slab = torch.log((torch.special.ndtr((ssa - shr) / tau) - torch.special.ndtr((-ssa - shr) / tau)).clamp_min(1e-12)) + math.log((1 - ssp) / (2 * ssa))
    l0 = math.log(math.exp(math.log(ssp) - math.log(ssw * math.sqrt(2 * math.pi))) + (1 - ssp) / (2 * ssa))
    return l0 - torch.logaddexp(lsp, slab)


PKEYS = ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso', 'fg', 'bg']


def refine_t(X, img_idx, S, masks, dev='cpu', steps=100, chunk=1024, prior=1.0, kap=0.25, emarg=True, ewarm=0.34, ekw=None,
             ew=1.0, fkw=None, log=None, q=1, pf=0, **kw):
    """X (n,32,32) uint8 (numpy or torch on dev), img_idx (B,), S (B,6) [variant, flip, ang, scale, tx, ty];
    masks (V,96,96) uint8 numpy or a uint8 torch tensor already on dev (preferred: upload once)."""
    ekw = dict(EKW if ekw is None else ekw); fkw = ekw if fkw is None else dict(fkw)
    o = dict(WIDE); o.update(kw)
    bmax, bmin, degmax, deghard, tmax = o.get('bmax', 1.0), o.get('bmin', 0.25), o['degmax'], o['deghard'], o['tmax']
    smin, smax, shw = o.get('smin', 0.62), o.get('smax', 1.45), o['shw']
    ssw, ssp, ssa, sson = o.get('ssw', 0.0), o.get('ssp', 0.78), o.get('ssa', 0.3), o.get('sson', 0.67)
    b0, ab = o.get('b0', 9.0), o.get('ab', 0.0)
    out = np.zeros(len(S), np.float32); oute = np.zeros(len(S), np.float32); PAR = {}
    M = masks if torch.is_tensor(masks) else torch.tensor(masks, dtype=torch.uint8, device=dev)
    xs = X if torch.is_tensor(X) else torch.tensor(np.asarray(X).astype(np.float32), device=dev)
    KR = max(2, int(math.ceil(3 * bmax))); kk = torch.arange(-KR, KR + 1, device=dev).float()
    img_idx = torch.as_tensor(np.asarray(img_idx), dtype=torch.long, device=dev); Sall = torch.tensor(np.asarray(S, np.float32), device=dev)
    for s0 in range(0, len(S), chunk):
        sl = slice(s0, min(len(S), s0 + chunk)); b = sl.stop - sl.start
        st = Sall[sl]; x = xs[img_idx[sl]]
        valid = ~((x == 25) | (x == 245)); hi = x >= 255; lo = x <= 0; mid = valid & ~hi & ~lo; vf = valid.float()
        mk = M[st[:, 0].long()].float()[:, None] / 255
        if pf: mk = F.avg_pool2d(mk, 3, 1, 1)   # antialiased renderer (tmpl8_lib.refine8): box prefilter + q x q supersampling
        fl = st[:, 1]
        ang = (st[:, 2] * math.pi / 180).clone().requires_grad_(True)
        ls = torch.log(st[:, 3]).clone().requires_grad_(True)
        lan = torch.zeros(b, device=dev, requires_grad=True); shr = torch.zeros(b, device=dev, requires_grad=True)
        tx = st[:, 4].clone().requires_grad_(True); ty = st[:, 5].clone().requires_grad_(True)
        bl = torch.full((b,), 0.6, device=dev, requires_grad=True)
        xv = torch.where(mid, x, torch.nan).view(b, -1)
        fg = torch.nanquantile(xv, 0.15, dim=1).clone().requires_grad_(True); bg = torch.nanquantile(xv, 0.75, dim=1).clone().requires_grad_(True)
        lsig = torch.full((b,), math.log(25.0), device=dev, requires_grad=True); leps = torch.full((b,), -3.0, device=dev, requires_grad=True)

        def model():
            s = torch.exp(ls); an = torch.exp(lan); c, sn = torch.cos(ang), torch.sin(ang)
            sx, sy = s * an * fl, s / an
            a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
            det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
            tnx, tny = tx * 2 / 32, ty * 2 / 32
            th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
            m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32 * q, 32 * q), align_corners=False), align_corners=False)
            if q > 1: m = F.avg_pool2d(m, q)
            bs = bl.clamp(bmin * 0.9, bmax * 1.1); k1 = torch.exp(-kk[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
            m = F.pad(m.view(1, b, 32, 32), (KR,) * 4, mode='replicate')
            m = F.conv2d(m, k1[:, None, None, :], groups=b); m = F.conv2d(m, k1[:, None, :, None], groups=b)
            return bg[:, None, None] + (fg - bg)[:, None, None] * m.view(b, 32, 32)

        def terms(with_e, kwe=ekw, ss=False):
            mu = model(); sig = torch.exp(lsig); eps = torch.sigmoid(leps)
            sd = torch.sqrt(sig[:, None, None] ** 2 + kap * kap * grad2(mu)) if kap > 0 else sig[:, None, None].expand_as(mu)
            ll = pll_map(x, mu, sd, eps, hi, lo, vf).sum((1, 2))
            deg = ang.abs() * 180 / math.pi
            pen = (F.relu(deg - degmax) / 8) ** 2 * 0.5 + (F.relu(deg - deghard) / 3) ** 2 \
                + (F.relu(math.log(smin) - ls) / 0.05) ** 2 + (F.relu(ls - math.log(smax)) / 0.05) ** 2 \
                + (lan / 0.06) ** 2 * 0.5 + (ss_pen(shr, ssw, ssp, ssa) if ss else (shr / shw) ** 2 * 0.5) + (F.relu(tx.abs() - tmax) / 1.5) ** 2 + (F.relu(ty.abs() - tmax) / 1.5) ** 2 \
                + (F.relu(bmin - bl) / 0.1) ** 2 + (F.relu(bl - bmax) / 0.1) ** 2 + ab * 0.5 * F.relu(bl - b0) ** 2
            e = emarg6(x, mu, sd, bg, sig, eps, hi, lo, vf, **kwe) if with_e else None
            return ll, pen, e, mu
        groups = [dict(params=[ang, lan, shr], lr=0.02), dict(params=[ls], lr=0.01), dict(params=[tx, ty], lr=0.15),
                  dict(params=[bl], lr=0.03 * max(1, bmax)), dict(params=[fg, bg], lr=2.0), dict(params=[lsig, leps], lr=0.05)]
        opt = torch.optim.Adam(groups)
        for it in range(steps):
            if it == steps * 2 // 3:
                for g in opt.param_groups: g['lr'] *= 0.3
            we = emarg and it >= int(ewarm * steps)
            ll, pen, e, _ = terms(we, fkw, ssw > 0 and it >= int(sson * steps)); loss = (-ll + prior * pen).sum() / 100
            if we: loss = loss - ew * e.sum() / 100
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ll, pen, e, mu = terms(True, ekw, ssw > 0); out[sl] = (ll - prior * pen).cpu().numpy(); oute[sl] = e.cpu().numpy()
            for k, v in dict(sig=torch.exp(lsig), blur=bl, scale=torch.exp(ls), ang=ang * 180 / math.pi, tx=tx, ty=ty, shear=shr,
                             eps=torch.sigmoid(leps), fg=fg, bg=bg, aniso=torch.exp(lan)).items():
                PAR.setdefault(k, []).append(v.detach().cpu().numpy().copy())
        if log: log(sl.stop, len(S))
    PAR = {k: np.concatenate(v) for k, v in PAR.items()}; PAR['erase'] = oute
    return out, PAR


# ---------------- coarse start search (tmpl4_score.coarse4 with the tmpl2 +-90 deg grid) ----------------
ANG = np.arange(-90, 91, 6.0); SC = 0.65 * (1.4 / 0.65) ** (np.arange(12) / 11)
POSES = [(fl, a, s) for fl in (1.0, -1.0) for a in ANG for s in SC]


def fwd_inv(fl, ang, s, an=1.0, sh=0.0):
    r = np.deg2rad(ang); R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    A = R @ np.array([[1, sh], [0, 1]]) @ np.diag([s * an * fl, s / an]); return np.linalg.inv(A)


def gk(sig):
    k = torch.arange(-2, 3).float(); k1 = torch.exp(-k ** 2 / (2 * sig ** 2)); k1 /= k1.sum(); return (k1[:, None] * k1[None])[None, None]


def prep(X):
    """Images (n,32,32) uint8 -> imputed float (salt/pepper -> 3x3 nan-median), as tmpl_score.prep."""
    X = X.astype(np.float32); sp = (X == 25) | (X == 245); Xi = X.copy()
    for n in range(len(X)):
        if not sp[n].any(): continue
        a = np.where(sp[n], np.nan, X[n]); pad = np.pad(a, 1, constant_values=np.nan)
        win = np.stack([pad[dy:dy + 32, dx:dx + 32] for dy in range(3) for dx in range(3)])
        med = np.nanmedian(win, 0); med = np.where(np.isnan(med), np.nanmedian(a), med)
        Xi[n][sp[n]] = med[sp[n]]
    return Xi


class Coarse:
    def __init__(s, dev, can=48, nsh=9, half=False):
        s.dev, s.can, s.nsh, s.half = dev, can, nsh, half
        th = torch.tensor(np.array([np.c_[fwd_inv(fl, a, sc) * (can / 32), np.zeros(2)] for fl, a, sc in POSES]), dtype=torch.float32)
        s.G = F.affine_grid(th, (len(POSES), 1, can, can), align_corners=False).to(dev); s.K = gk(0.6).to(dev)

    def render(s, mask96):
        m = F.grid_sample(mask96[None, None].expand(len(POSES), 1, 96, 96), s.G, align_corners=False)
        m = F.conv2d(F.pad(m, (2, 2, 2, 2), mode='replicate'), s.K)
        m = F.avg_pool2d(m, 2); assert m.shape[-1] - 15 == s.nsh
        t = F.unfold(m, 16).permute(0, 2, 1).reshape(-1, 256)
        t = t - t.mean(1, keepdim=True); t = t / (t.norm(dim=1, keepdim=True) + 1e-6)
        return t.half() if s.half else t

    def decode(s, row):
        p, w = divmod(int(row), s.nsh * s.nsh); i, j = divmod(w, s.nsh); fl, a, sc = POSES[p]; h = s.nsh - 1
        return fl, a, sc, h - 2 * j, h - 2 * i

    def __call__(s, Xi, pairs, cls_var, Mdev, R=16, per_var=6, bs=8192):
        """Xi imputed float (n,32,32); pairs (Q,2) (image, class); Mdev (V,96,96) uint8 on dev -> rho (Q,), S (Q,R,6)."""
        dev = s.dev; nsh = s.nsh
        x = F.avg_pool2d(torch.tensor(255 - Xi, device=dev)[:, None], 2)[:, 0].reshape(len(Xi), 256)
        x = x - x.mean(1, keepdim=True); x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
        if s.half: x = x.half()
        pv = np.array([(q, v) for q, (n, c) in enumerate(pairs) for v in cls_var[c]])
        order = np.argsort(pv[:, 1], kind='stable'); pv = pv[order]
        NP = len(POSES); nang = len(ANG); nsc = len(SC); W = nsh * nsh
        best = np.full((len(pv), per_var), -2.0, np.float32); brow = np.zeros((len(pv), per_var), np.int64)
        vs, st = np.unique(pv[:, 1], return_index=True); st = list(st) + [len(pv)]
        pidx = torch.tensor(pairs[pv[:, 0], 0], device=dev)
        with torch.no_grad():
            for k, v in enumerate(vs):
                T = s.render(Mdev[int(v)].float() / 255)
                for a0 in range(st[k], st[k + 1], bs):
                    a1 = min(st[k + 1], a0 + bs)
                    r = (x[pidx[a0:a1]] @ T.T).float()
                    rp, ra = r.view(len(r), NP, W).max(2)
                    rp2 = rp.view(len(r), 2, nang, nsc); rs, si = rp2.max(3)
                    pad = F.pad(rs.view(-1, 1, nang), (1, 1), value=-9).view(len(r), 2, nang + 2)
                    lm = (rs >= pad[..., :-2]) & (rs >= pad[..., 2:])
                    sc = torch.where(lm, rs, torch.full_like(rs, -5)).view(len(r), -1)
                    tv, ti = sc.topk(per_var, 1)
                    f_ = ti // nang; a_ = ti % nang; s_ = si.view(len(r), -1).gather(1, ti)
                    pose = (f_ * nang + a_) * nsc + s_
                    best[a0:a1] = tv.cpu().numpy(); brow[a0:a1] = (pose * W + ra.gather(1, pose)).cpu().numpy()
        rho = np.full(len(pairs), -2.0, np.float32); starts = [[] for _ in range(len(pairs))]
        for (q, v), b, r in zip(pv, best, brow):
            rho[q] = max(rho[q], b[0]); starts[q] += [(b[j], v, r[j]) for j in range(per_var) if b[j] > -4]
        S = np.zeros((len(pairs), R, 6), np.float32)
        for q in range(len(pairs)):
            sq = sorted(starts[q], key=lambda z: -z[0])[:R]; sq = sq + [sq[0]] * (R - len(sq))
            S[q] = [(v,) + s.decode(r) for _, v, r in sq]
        return rho, S
