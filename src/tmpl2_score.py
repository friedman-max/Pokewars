"""tmpl2: template likelihood with the 3-tier generator finding (src/gen_model.py): coarse grid of tmpl_score extended
to +-90 deg (step 6), refinement by gen_fit.refine_x with relaxed priors (rotation flat to 90, shift ~9, blur up to 1.6,
shear ~0.15). tmpl_score's module globals are patched (same as out/gen/hyp2.py 'ang90'), so import this module, not
tmpl_score, in processes that use tmpl2."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import math, numpy as np, torch, torch.nn.functional as F
import tmpl_score as ts
from gen_fit import refine_x
torch.set_num_threads(int(os.environ.get('NT', '2')))

ts.ANG = np.arange(-90, 91, 6.0); ts.POSES = [(fl, a, s) for fl in (1.0, -1.0) for a in ts.ANG for s in ts.SC]
ts.TH44 = torch.tensor(np.array([np.c_[ts.fwd_inv(fl, a, s) * (ts.CAN / 32), np.zeros(2)] for fl, a, s in ts.POSES]), dtype=torch.float32)
ts.G44 = F.affine_grid(ts.TH44, (len(ts.POSES), 1, ts.CAN, ts.CAN), align_corners=False)
prep, coarse, LOG2PI = ts.prep, ts.coarse, ts.LOG2PI
WIDE = dict(degmax=90, deghard=95, tmax=9, bmax=1.6, shw=0.15)


def refine(X, img_idx, S, masks, steps=100, prior=1.0, chunk=2048, **kw):
    """= gen_fit.refine_x(poly=0, field=0, fgnoise=False) with WIDE priors, but separable blur (same result, faster)."""
    o = dict(WIDE); o.update(kw)
    return refine_sep(X, img_idx, S, masks, steps=steps, prior=prior, chunk=chunk, **o)


def refine_sep(X, img_idx, S, masks, steps=100, chunk=2048, prior=1.0, bmax=1.0, bmin=0.25, degmax=32, deghard=62, tmax=6,
               smin=0.62, smax=1.45, shw=0.1):
    out = np.zeros(len(S), np.float32); M = torch.tensor(masks, dtype=torch.uint8); PAR = {}
    xs = torch.tensor(X.astype(np.float32)); KR = max(2, int(math.ceil(3 * bmax))); kk = torch.arange(-KR, KR + 1).float()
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
        xv = torch.where(mid, x, torch.nan).view(b, -1)
        fg = torch.nanquantile(xv, 0.15, dim=1).clone().requires_grad_(True); bg = torch.nanquantile(xv, 0.75, dim=1).clone().requires_grad_(True)
        lsig = torch.full((b,), math.log(25.0), requires_grad=True); leps = torch.full((b,), -3.0, requires_grad=True)

        def model():
            s = torch.exp(ls); an = torch.exp(lan); c, sn = torch.cos(ang), torch.sin(ang)
            sx, sy = s * an * fl, s / an
            a11 = c * sx; a12 = c * shr * sy - sn * sy; a21 = sn * sx; a22 = sn * shr * sy + c * sy
            det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det
            tnx, tny = tx * 2 / 32, ty * 2 / 32
            th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)
            m = F.grid_sample(mk, F.affine_grid(th, (b, 1, 32, 32), align_corners=False), align_corners=False)
            bs = bl.clamp(bmin * 0.9, bmax * 1.1); k1 = torch.exp(-kk[None] ** 2 / (2 * bs[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)
            m = F.pad(m.view(1, b, 32, 32), (KR,) * 4, mode='replicate')
            m = F.conv2d(m, k1[:, None, None, :], groups=b); m = F.conv2d(m, k1[:, None, :, None], groups=b)
            return bg[:, None, None] + (fg - bg)[:, None, None] * m.view(b, 32, 32)

        def nll():
            mu = model(); sig = torch.exp(lsig)[:, None, None]; eps = torch.sigmoid(leps)[:, None, None]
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
                + (F.relu(bmin - bl) / 0.1) ** 2 + (F.relu(bl - bmax) / 0.1) ** 2
            return -ll, pen
        groups = [dict(params=[ang, lan, shr], lr=0.02), dict(params=[ls], lr=0.01), dict(params=[tx, ty], lr=0.15),
                  dict(params=[bl], lr=0.03 * max(1, bmax)), dict(params=[fg, bg], lr=2.0), dict(params=[lsig, leps], lr=0.05)]
        opt = torch.optim.Adam(groups)
        for it in range(steps):
            if it == steps * 2 // 3:
                for g in opt.param_groups: g['lr'] *= 0.3
            nl, pen = nll(); loss = (nl + prior * pen).sum() / 100
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            nl, pen = nll(); out[sl] = (-nl - prior * pen).numpy()
            for k, v in dict(sig=torch.exp(lsig), blur=bl, scale=torch.exp(ls), ang=ang * 180 / math.pi, tx=tx, ty=ty, shear=shr).items():
                PAR.setdefault(k, []).append(v.detach().numpy().copy())
    return out, {k: np.concatenate(v) for k, v in PAR.items()}
