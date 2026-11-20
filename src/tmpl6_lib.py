"""tmpl6: template fit with the tmpl5 model corrections moved INSIDE the fit objective.
refine6 = tmpl3_score.refine3 (WIDE priors, same parametrisation / optimiser / steps) with
  * edge-jitter variance in the likelihood: per-pixel Gaussian variance sig^2 + (kap |grad mu|)^2 (central differences,
    replicate border), also used for the clipped (0/255) pixels;
  * the tmpl5 empirical-Bayes random-erasing marginal (rect sides U{2..9} px, pe .9, pe2 .5, fill = background) added to
    the objective from step ewarm*steps on (emarg), so pose/blur/shear are fitted under the erasure model;
  * optional overrides of the pose priors (shw, bmax, ...) through **kw.
Returns ll (fit log-lik incl. edge term, minus prior penalty), PAR (+ 'erase' = final erasure log-gain), optional mu."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import math, numpy as np, torch, torch.nn.functional as F
import tmpl2_score as t2  # noqa: F401 (+-90 grid patch)
from tmpl2_score import LOG2PI, WIDE
from tmpl5_erase import rect_lme_w
torch.set_num_threads(int(os.environ.get('NT', '2')))

EHW = [(h, w) for h in range(2, 10) for w in range(2, 10)]
EKW = dict(pe=0.9, pe2=0.5, hw=EHW, logw=np.zeros(len(EHW)), pad=0)


def grad2(mu):
    p = F.pad(mu[:, None], (1, 1, 1, 1), mode='replicate')[:, 0]
    gx = (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / 2; gy = (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) / 2
    return gx ** 2 + gy ** 2


def pll_map(x, m, sd, eps, hi, lo, valid):
    """per-pixel log-lik with per-pixel sd map (b,32,32) -> (b,32,32) (masked by valid)."""
    z = (x - m) / sd
    lg = -0.5 * z ** 2 - torch.log(sd) - 0.5 * LOG2PI
    lhi = torch.special.log_ndtr((m - 254.5) / sd); llo = torch.special.log_ndtr((0.5 - m) / sd)
    lin = torch.where(hi, lhi, torch.where(lo, llo, lg)); e = eps[:, None, None]
    return torch.logaddexp(torch.log1p(-e) + lin, torch.log(e / 256.0).expand_as(lin)) * valid


def rect_lme2(g, hw, logw):
    """-> (log mean_r e^{g(r)}, (h, w, top, left) of the best rect per row). g (b,32,32)."""
    I = F.pad(g.cumsum(1).cumsum(2), (1, 0, 1, 0)); lse = []; bv = []; bi = []
    for h, w in hw:
        s = (I[:, h:, w:] - I[:, :-h, w:] - I[:, h:, :-w] + I[:, :-h, :-w]).reshape(len(g), -1)
        lse.append(torch.logsumexp(s, 1) - math.log(s.shape[1]))
        with torch.no_grad(): v, i = s.max(1); bv.append(v); bi.append(i)
    lw = torch.tensor(logw, dtype=torch.float32); lw = lw - torch.logsumexp(lw, 0)
    with torch.no_grad():
        k = torch.stack(bv, 1).argmax(1); ii = torch.stack(bi, 1).gather(1, k[:, None])[:, 0]
        H = torch.tensor([h for h, w in hw])[k]; W = torch.tensor([w for h, w in hw])[k]
        top = ii // (33 - W); left = ii % (33 - W)
    return torch.logsumexp(torch.stack(lse, 1) + lw[None], 1), (H, W, top, left)


def emarg6(x, mu, sdmap, bg, sig, eps, hi, lo, valid, pe, pe2, hw, logw, pad=0, two='excl'):
    """erasure log-gain: erased rect -> flat background (variance sig^2, no edge term) vs fitted mu (edge-aware sd).
    two='excl': the second erasure's mean gain is computed with the best first rect's pixels removed from g (the
    independent-pairs approximation 2*lm double-counts a dominant rect: its gain G enters twice; a fit with the erasure
    term inside the objective exploits that); two='indep' = tmpl5 formula."""
    sb = sig[:, None, None].expand_as(mu)
    g = pll_map(x, bg[:, None, None].expand_as(mu), sb, eps, hi, lo, valid) - pll_map(x, mu, sdmap, eps, hi, lo, valid)
    lm, (H, W, t0, l0) = rect_lme2(g, hw, logw)
    if two == 'excl' and pe2 > 0:
        ar = torch.arange(32)
        R = ((ar[None] >= t0[:, None]) & (ar[None] < (t0 + H)[:, None]))[:, :, None] & ((ar[None] >= l0[:, None]) & (ar[None] < (l0 + W)[:, None]))[:, None, :]
        lm2 = rect_lme2(g * (~R).float(), hw, logw)[0]; tw = math.log(pe2) + lm + lm2
    else: tw = math.log(pe2) + 2 * lm if pe2 > 0 else torch.full_like(lm, -1e9)
    one = math.log1p(-pe2) + lm
    return torch.logaddexp(torch.tensor(math.log(1 - pe)) if pe < 1 else torch.tensor(-1e9), math.log(pe) + torch.logaddexp(one, tw))


def refine6(X, img_idx, S, masks, steps=100, chunk=1024, prior=1.0, ret_mu=False, kap=0.25, emarg=True, ewarm=0.34, ekw=None,
            ew=1.0, fkw=None, **kw):
    """ekw: erasure prior used for the final score; fkw: (cheaper) erasure prior used inside the fit objective (default ekw)."""
    ekw = dict(EKW if ekw is None else ekw); fkw = ekw if fkw is None else dict(fkw)
    o = dict(WIDE); o.update(kw)
    bmax, bmin, degmax, deghard, tmax = o.get('bmax', 1.0), o.get('bmin', 0.25), o['degmax'], o['deghard'], o['tmax']
    smin, smax, shw = o.get('smin', 0.62), o.get('smax', 1.45), o['shw']
    bpen = o.get('bpen', 0.0)   # optional extra Gaussian-ish blur prior: bpen * (bl - bmin)^2 / 2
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

        def terms(with_e, kwe=ekw):
            mu = model(); sig = torch.exp(lsig); eps = torch.sigmoid(leps)
            sd = torch.sqrt(sig[:, None, None] ** 2 + kap * kap * grad2(mu)) if kap > 0 else sig[:, None, None].expand_as(mu)
            ll = pll_map(x, mu, sd, eps, hi, lo, vf).sum((1, 2))
            deg = ang.abs() * 180 / math.pi
            pen = (F.relu(deg - degmax) / 8) ** 2 * 0.5 + (F.relu(deg - deghard) / 3) ** 2 \
                + (F.relu(math.log(smin) - ls) / 0.05) ** 2 + (F.relu(ls - math.log(smax)) / 0.05) ** 2 \
                + (lan / 0.06) ** 2 * 0.5 + (shr / shw) ** 2 * 0.5 + (F.relu(tx.abs() - tmax) / 1.5) ** 2 + (F.relu(ty.abs() - tmax) / 1.5) ** 2 \
                + (F.relu(bmin - bl) / 0.1) ** 2 + (F.relu(bl - bmax) / 0.1) ** 2 + bpen * 0.5 * F.relu(bl - bmin) ** 2
            e = emarg6(x, mu, sd, bg, sig, eps, hi, lo, vf, **kwe) if with_e else None
            return ll, pen, e, mu
        groups = [dict(params=[ang, lan, shr], lr=0.02), dict(params=[ls], lr=0.01), dict(params=[tx, ty], lr=0.15),
                  dict(params=[bl], lr=0.03 * max(1, bmax)), dict(params=[fg, bg], lr=2.0), dict(params=[lsig, leps], lr=0.05)]
        opt = torch.optim.Adam(groups)
        for it in range(steps):
            if it == steps * 2 // 3:
                for g in opt.param_groups: g['lr'] *= 0.3
            we = emarg and it >= int(ewarm * steps)
            ll, pen, e, _ = terms(we, fkw); loss = (-ll + prior * pen).sum() / 100
            if we: loss = loss - ew * e.sum() / 100
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            ll, pen, e, mu = terms(True); out[sl] = (ll - prior * pen).numpy(); oute[sl] = e.numpy()
            if ret_mu: MU[sl] = mu.numpy()
            for k, v in dict(sig=torch.exp(lsig), blur=bl, scale=torch.exp(ls), ang=ang * 180 / math.pi, tx=tx, ty=ty, shear=shr,
                             eps=torch.sigmoid(leps), fg=fg, bg=bg, aniso=torch.exp(lan)).items():
                PAR.setdefault(k, []).append(v.detach().numpy().copy())
    PAR = {k: np.concatenate(v) for k, v in PAR.items()}; PAR['erase'] = oute
    return (out, PAR, MU) if ret_mu else (out, PAR)
