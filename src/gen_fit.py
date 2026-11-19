"""Template fit with an extended corruption model (copy of tmpl_score.refine with options), used to test generator hypotheses.
opts: bmin/bmax (soft blur range, px; kernel radius grows to cover it), degmax/deghard/tmax/smin/smax/shw (pose prior ranges),
      poly (0: flat background; 1: + linear ramp; 2: + quadratic) additive low-order background field,
      fgnoise (extra noise sigma multiplier inside the silhouette, fitted), returns params dict."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import math, time, numpy as np, torch, torch.nn.functional as F
LOG2PI = math.log(2 * math.pi)


def refine_x(X, img_idx, S, masks, steps=100, chunk=2048, prior=1.0, bmax=1.0, poly=0, fgnoise=False, ret_mu=False, log=False,
             bmin=0.25, pre=None, field=0, ftau=0.2, fblur=2.2, degmax=32, deghard=62, tmax=6, smin=0.62, smax=1.45, shw=0.1):
    """field>0: additive smooth random field = white noise on a 32x32 grid blurred by Gaussian fblur px, MAP-estimated
    with prior std ftau*sigma per pixel of the field (i.e. correlated-noise component)."""
    out = np.zeros(len(S), np.float32); M = torch.tensor(masks, dtype=torch.uint8)
    MU = np.zeros((len(S), 32, 32), np.float32) if ret_mu else None; PAR = {}
    xs = torch.tensor(X.astype(np.float32)); KR = max(2, int(math.ceil(3 * bmax)))
    kk = torch.arange(-KR, KR + 1).float()
    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 32), torch.linspace(-1, 1, 32), indexing='ij')
    basis = torch.stack([xx, yy, xx * yy, xx ** 2 - 1 / 3, yy ** 2 - 1 / 3])[: (0 if poly == 0 else 2 if poly == 1 else 5)]
    if field:
        fr = int(math.ceil(3 * fblur)); fk = torch.exp(-torch.arange(-fr, fr + 1).float() ** 2 / (2 * fblur ** 2))
        fk = fk / fk.pow(2).sum().sqrt()          # unit-variance output for unit white input (2-D: separable, norm per axis)
        FK = (fk[:, None] * fk[None])[None, None]
        def smooth(w): return F.conv2d(F.pad(w, (fr,) * 4, mode='circular'), FK) * ftau
    for s0 in range(0, len(S), chunk):
        sl = slice(s0, min(len(S), s0 + chunk)); b = sl.stop - sl.start
        st = torch.tensor(S[sl]); x = xs[img_idx[sl]]
        valid = ~((x == 25) | (x == 245)); hi = x >= 255; lo = x <= 0; mid = valid & ~hi & ~lo
        mk = M[st[:, 0].long()].float()[:, None] / 255
        if pre is not None: mk = pre(mk)
        fl = st[:, 1]
        ang = (st[:, 2] * math.pi / 180).clone().requires_grad_(True)
        ls = torch.log(st[:, 3]).clone().requires_grad_(True)
        lan = torch.zeros(b, requires_grad=True); shr = torch.zeros(b, requires_grad=True)
        tx = st[:, 4].clone().requires_grad_(True); ty = st[:, 5].clone().requires_grad_(True)
        bl = torch.full((b,), 0.6, requires_grad=True)
        xv = torch.where(mid, x, torch.nan).view(b, -1)
        fg = torch.nanquantile(xv, 0.15, dim=1).clone().requires_grad_(True); bg = torch.nanquantile(xv, 0.75, dim=1).clone().requires_grad_(True)
        lsig = torch.full((b,), math.log(25.0), requires_grad=True); leps = torch.full((b,), -3.0, requires_grad=True)
        pc = torch.zeros(b, len(basis), requires_grad=True); lfn = torch.zeros(b, requires_grad=True)
        fw = torch.zeros(b, 1, 32, 32, requires_grad=True)

        def model():
            s = torch.exp(ls); an = torch.exp(lan); c, sn = torch.cos(ang), torch.sin(ang)
            sx, sy = s * an * fl, s / an
            a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
            det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
            tnx, tny = tx * 2 / 32, ty * 2 / 32
            th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
            m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32, 32), align_corners=False), align_corners=False)
            bs = bl.clamp(bmin * 0.9, bmax * 1.1); k1 = torch.exp(-kk[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
            ker = (k1[:, :, None] * k1[:, None, :])[:, None]
            m = F.conv2d(F.pad(m.view(1, b, 32, 32), (KR,) * 4, mode='replicate'), ker, groups=b).view(b, 32, 32)
            mu = bg[:, None, None] + (fg - bg)[:, None, None] * m
            if len(basis): mu = mu + torch.einsum('bk,kij->bij', pc, basis)
            if field: mu = mu + smooth(fw)[:, 0] * torch.exp(lsig)[:, None, None]
            return mu, m

        def nll():
            mu, m = model(); sig = torch.exp(lsig)[:, None, None]
            if fgnoise: sig = sig * torch.exp(lfn[:, None, None] * m)
            eps = torch.sigmoid(leps)[:, None, None]
            z = (x - mu) / sig
            lg = -0.5 * z ** 2 - torch.log(sig) - 0.5 * LOG2PI
            lhi = torch.special.log_ndtr((mu - 254.5) / sig); llo = torch.special.log_ndtr((0.5 - mu) / sig)
            lin = torch.where(hi, lhi, torch.where(lo, llo, lg))
            ll = torch.logaddexp(torch.log1p(-eps) + lin, torch.log(eps / 256.0).expand_as(lin))
            ll = (ll * valid).sum((1, 2))
            deg = ang.abs() * 180 / math.pi
            pen = (F.relu(deg - degmax) / 8) ** 2 * 0.5 + (F.relu(deg - deghard) / 3) ** 2 \
                + (F.relu(math.log(smin) - ls) / 0.05) ** 2 + (F.relu(ls - math.log(smax)) / 0.05) ** 2 \
                + (lan / 0.06) ** 2 * 0.5 + (shr / shw) ** 2 * 0.5 + (F.relu(tx.abs() - tmax) / 1.5) ** 2 + (F.relu(ty.abs() - tmax) / 1.5) ** 2 \
                + (F.relu(bmin - bl) / 0.1) ** 2 + (F.relu(bl - bmax) / 0.1) ** 2 + (pc ** 2).sum(1) / (2 * 15.0 ** 2) + (lfn / 0.3) ** 2 * 0.5 + (0.5 * (fw ** 2).sum((1, 2, 3)) if field else 0)
            return -ll, pen
        groups = [dict(params=[ang, lan, shr], lr=0.02), dict(params=[ls], lr=0.01), dict(params=[tx, ty], lr=0.15),
                  dict(params=[bl], lr=0.03 * max(1, bmax)), dict(params=[fg, bg], lr=2.0), dict(params=[lsig, leps, lfn], lr=0.05),
                  dict(params=[pc], lr=1.0), dict(params=[fw], lr=0.05)]
        opt = torch.optim.Adam(groups)
        for it in range(steps):
            if it == steps * 2 // 3:
                for g in opt.param_groups: g['lr'] *= 0.3
            nl, pen = nll(); loss = (nl + prior * pen).sum() / 100
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            nl, pen = nll(); out[sl] = (-nl - prior * pen).numpy()
            if ret_mu: MU[sl] = model()[0].numpy()
            for k, v in dict(fg=fg, bg=bg, sig=torch.exp(lsig), eps=torch.sigmoid(leps), blur=bl, scale=torch.exp(ls),
                             ang=ang * 180 / math.pi, lfn=lfn, tx=tx, ty=ty, shear=shr, aniso=torch.exp(lan)).items():
                PAR.setdefault(k, []).append(v.detach().numpy().copy())
        if log: print(f'  refine_x {sl.stop}/{len(S)}', flush=True)
    PAR = {k: np.concatenate(v) for k, v in PAR.items()}
    return (out, PAR, MU) if ret_mu else (out, PAR)


def render(maps, fl, ang, scale, aniso, shear, tx, ty, blur, KR=4):
    """Warp (B,H,W) maps into 32x32 exactly as refine_x's model (ang in degrees). Returns (B,32,32) numpy."""
    T = lambda a: torch.as_tensor(np.asarray(a, np.float32))
    mk = T(maps)[:, None]; b = len(mk); fl, ang, s, an, shr, tx, ty, bl = map(T, (fl, ang, scale, aniso, shear, tx, ty, blur))
    ang = ang * math.pi / 180; c, sn = torch.cos(ang), torch.sin(ang); sx, sy = s * an * fl, s / an
    a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
    det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
    tnx, tny = tx * 2 / 32, ty * 2 / 32
    th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
    m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32, 32), align_corners=False), align_corners=False)
    kk = torch.arange(-KR, KR + 1).float(); k1 = torch.exp(-kk[None] ** 2 / (2 * bl.clamp(0.2)[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
    ker = (k1[:, :, None] * k1[:, None, :])[:, None]
    return F.conv2d(F.pad(m.view(1, b, 32, 32), (KR,) * 4, mode='replicate'), ker, groups=b).view(b, 32, 32).numpy()
