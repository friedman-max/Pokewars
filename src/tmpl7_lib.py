"""tmpl7: refine7 = tmpl6_lib.refine6 (edge-jitter variance + in-fit erasure marginal) plus in-fit pose priors from the
generator (src/gen_model.py) that the tmpl6 fits lacked:
  * spike-and-slab shear prior (generator: shear = 0 with prob ~.78-.92 per tier, else U(+-.15..+-.30)):
      pen = -log(ssp N(shr; 0, ssw) + (1-ssp) U_soft(shr; +-ssa)) + const, switched on from step sson*steps (before that
      the WIDE Gaussian shear prior is used so a genuinely sheared fit can first leave the spike basin);
  * one-sided blur prior ab/2 * relu(bl - b0)^2 (b0/ab), on for the whole fit.
The returned score includes the active prior penalties (same convention as refine6: ll - prior * pen)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import math, numpy as np, torch, torch.nn.functional as F
from tmpl2_score import WIDE
from tmpl6_lib import EKW, grad2, pll_map, emarg6
torch.set_num_threads(int(os.environ.get('NT', '2')))


def ss_pen(shr, ssw, ssp, ssa):
    """spike-and-slab shear penalty, zero at shr = 0."""
    lsp = math.log(ssp) - 0.5 * (shr / ssw) ** 2 - math.log(ssw * math.sqrt(2 * math.pi))
    tau = 0.02
    slab = torch.log((torch.special.ndtr((ssa - shr) / tau) - torch.special.ndtr((-ssa - shr) / tau)).clamp_min(1e-12)) + math.log((1 - ssp) / (2 * ssa))
    l0 = math.log(math.exp(math.log(ssp) - math.log(ssw * math.sqrt(2 * math.pi))) + (1 - ssp) / (2 * ssa))
    return l0 - torch.logaddexp(lsp, slab)


def refine7(X, img_idx, S, masks, steps=100, chunk=1024, prior=1.0, ret_mu=False, kap=0.25, emarg=True, ewarm=0.34, ekw=None,
            ew=1.0, fkw=None, **kw):
    """ekw: erasure prior used for the final score; fkw: (cheaper) erasure prior used inside the fit objective (default ekw)."""
    ekw = dict(EKW if ekw is None else ekw); fkw = ekw if fkw is None else dict(fkw)
    o = dict(WIDE); o.update(kw)
    bmax, bmin, degmax, deghard, tmax = o.get('bmax', 1.0), o.get('bmin', 0.25), o['degmax'], o['deghard'], o['tmax']
    smin, smax, shw = o.get('smin', 0.62), o.get('smax', 1.45), o['shw']
    ssw, ssp, ssa, sson = o.get('ssw', 0.0), o.get('ssp', 0.78), o.get('ssa', 0.3), o.get('sson', 0.67)
    b0, ab = o.get('b0', 9.0), o.get('ab', 0.0)
    out = np.zeros(len(S), np.float32); oute = np.zeros(len(S), np.float32); M = torch.tensor(masks, dtype=torch.uint8); PAR = {}
    MU = np.zeros((len(S), 32, 32), np.float32) if ret_mu else None
    xs = torch.tensor(X.astype(np.float32)); KR = max(2, int(math.ceil(3 * bmax))); kk = torch.arange(-KR, KR + 1).float()
    for s0 in range(0, len(S), chunk):
        sl = slice(s0, min(len(S), s0 + chunk)); b = sl.stop - sl.start
        st = torch.tensor(S[sl]); x = xs[img_idx[sl]]
        valid = ~((x == 25) | (x == 245)); hi = x >= 255; lo = x <= 0; mid = valid & ~hi & ~lo; vf = valid.float()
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
            ll, pen, e, mu = terms(True, ekw, ssw > 0); out[sl] = (ll - prior * pen).numpy(); oute[sl] = e.numpy()
            if ret_mu: MU[sl] = mu.numpy()
            for k, v in dict(sig=torch.exp(lsig), blur=bl, scale=torch.exp(ls), ang=ang * 180 / math.pi, tx=tx, ty=ty, shear=shr,
                             eps=torch.sigmoid(leps), fg=fg, bg=bg, aniso=torch.exp(lan)).items():
                PAR.setdefault(k, []).append(v.detach().numpy().copy())
    PAR = {k: np.concatenate(v) for k, v in PAR.items()}; PAR['erase'] = oute
    return (out, PAR, MU) if ret_mu else (out, PAR)
