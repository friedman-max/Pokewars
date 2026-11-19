"""tmpl3: extensions of the tmpl2 template likelihood (tmpl2_score is imported, so the +-90 deg coarse grid patch applies).
  coarse3(Xi, pairs, cv, M, R, per_var)  - like tmpl_score.coarse but keeps the best `per_var` poses per variant (NMS on
                                           pose so that the starts differ in flip/angle), returns the best R starts.
  refine3(X, img_idx, S, masks, ...)     - tmpl2 refine_sep (WIDE priors) + optional ret_mu, and an optional post-hoc
                                           random-erasing marginal (erase=True): the generator erases 0-2 rectangles of
                                           the silhouette (filled with background); the fitted model is scored with
                                           log sum_rect p(rect) p(x | mu with rect erased) (blur ignored inside rect).
"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import math, time, numpy as np, torch, torch.nn.functional as F
import tmpl2_score as t2
import tmpl_score as ts
from tmpl2_score import prep, LOG2PI, WIDE
torch.set_num_threads(int(os.environ.get('NT', '2')))


def coarse3(Xi, pairs, cls_var, masks, R=8, per_var=4):
    x = F.avg_pool2d(torch.tensor(255 - Xi)[:, None], 2)[:, 0].reshape(len(Xi), 256)
    x = x - x.mean(1, keepdim=True); x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
    pv = np.array([(q, v) for q, (n, c) in enumerate(pairs) for v in cls_var[c]])
    order = np.argsort(pv[:, 1], kind='stable'); pv = pv[order]
    NP = len(ts.POSES); nang = len(ts.ANG); nsc = len(ts.SC)
    best = np.full((len(pv), per_var), -2.0, np.float32); brow = np.zeros((len(pv), per_var), np.int64)
    vs, st = np.unique(pv[:, 1], return_index=True); st = list(st) + [len(pv)]
    with torch.no_grad():
        for k, v in enumerate(vs):
            sl = slice(st[k], st[k + 1]); T = ts.render_coarse(torch.tensor(masks[v], dtype=torch.float32) / 255)
            r = x[pairs[pv[sl, 0], 0]] @ T.T
            rp, ra = r.view(len(r), NP, ts.NSH * ts.NSH).max(2)                      # best shift per pose
            # best scale per (flip, angle) -> (b, 2*nang)
            ra2 = ra.view(len(r), 2, nang, nsc); rp2 = rp.view(len(r), 2, nang, nsc)
            rs, si = rp2.max(3)                                                     # (b,2,nang)
            # NMS over angle: local maxima along angle (circular not needed: +-90 ends are distinct poses)
            pad = F.pad(rs.view(-1, 1, nang), (1, 1), value=-9).view(len(r), 2, nang + 2)
            lm = (rs >= pad[..., :-2]) & (rs >= pad[..., 2:])
            sc = torch.where(lm, rs, torch.full_like(rs, -5)).view(len(r), -1)
            tv, ti = sc.topk(per_var, 1)
            fa = ti; f_ = fa // nang; a_ = fa % nang; s_ = si.view(len(r), -1).gather(1, fa)
            pose = (f_ * nang + a_) * nsc + s_
            sh = ra.gather(1, pose)
            best[sl] = tv.numpy(); brow[sl] = (pose * ts.NSH * ts.NSH + sh).numpy()
    rho = np.full(len(pairs), -2.0, np.float32); starts = [[] for _ in range(len(pairs))]
    for (q, v), b, r in zip(pv, best, brow):
        rho[q] = max(rho[q], b[0]); starts[q] += [(b[j], v, r[j]) for j in range(per_var) if b[j] > -4]
    S = np.zeros((len(pairs), R, 6), np.float32)
    for q in range(len(pairs)):
        s = sorted(starts[q], key=lambda z: -z[0])[:R]; s = s + [s[0]] * (R - len(s))
        S[q] = [(v,) + ts.decode(r) for _, v, r in s]
    return rho, S


def erase_marginal(x, mu, bg, sig, eps, valid, pe=0.8, pe2=0.35, sizes=(3, 4, 5, 6)):
    """x, mu (b,32,32); bg, sig, eps (b,). Post-hoc log-lik gain of the random-erasing mixture:
    log[(1-pe) + pe*((1-pe2) mean_r e^{g_r} + pe2 (mean_r e^{g_r})^2)] with g_r = sum_{p in r} [ll(x|bg) - ll(x|mu)]
    (two erasures approximated as independent; rect centres uniform on the grid, sizes uniform)."""
    def pll(m):
        z = (x - m) / sig[:, None, None]
        lg = -0.5 * z ** 2 - torch.log(sig)[:, None, None] - 0.5 * LOG2PI
        hi = x >= 255; lo = x <= 0
        lhi = torch.special.log_ndtr((m - 254.5) / sig[:, None, None]); llo = torch.special.log_ndtr((0.5 - m) / sig[:, None, None])
        lin = torch.where(hi, lhi, torch.where(lo, llo, lg)); e = eps[:, None, None]
        return torch.logaddexp(torch.log1p(-e) + lin, torch.log(e / 256.0)) * valid
    g = pll(bg[:, None, None].expand_as(mu)) - pll(mu)                       # (b,32,32)
    I = F.pad(g.cumsum(1).cumsum(2), (1, 0, 1, 0))                             # integral image (b,33,33)
    lse = []
    for h in sizes:
        for w in sizes:
            s = I[:, h:, w:] - I[:, :-h, w:] - I[:, h:, :-w] + I[:, :-h, :-w]  # (b,33-h,33-w)
            lse.append(s.reshape(len(x), -1))
    A = torch.cat(lse, 1); lm = torch.logsumexp(A, 1) - math.log(A.shape[1])  # log mean e^{g}
    one = torch.log1p(-torch.tensor(pe2)) + lm; two = math.log(pe2) + 2 * lm
    return torch.logaddexp(torch.tensor(math.log(1 - pe)), math.log(pe) + torch.logaddexp(one, two))


def refine3(X, img_idx, S, masks, steps=100, chunk=2048, prior=1.0, ret_mu=False, erase=False, erase_kw=None, emarg=False, ewarm=0.34, **kw):
    """emarg=True: from step ewarm*steps on, the fit objective includes the random-erasing marginal (differentiable), so the
    pose is fit under the erasure model (implies erase=True: PAR['erase'] = final erasure gain; total score = out + erase)."""
    erase = erase or emarg
    o = dict(WIDE); o.update(kw)
    bmax, bmin, degmax, deghard, tmax = o.get('bmax', 1.0), o.get('bmin', 0.25), o['degmax'], o['deghard'], o['tmax']
    smin, smax, shw = o.get('smin', 0.62), o.get('smax', 1.45), o['shw']
    out = np.zeros(len(S), np.float32); oute = np.zeros(len(S), np.float32); M = torch.tensor(masks, dtype=torch.uint8); PAR = {}
    MU = np.zeros((len(S), 32, 32), np.float32) if ret_mu else None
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
            if emarg and it >= int(ewarm * steps):
                loss = loss - erase_marginal(x, model(), bg, torch.exp(lsig), torch.sigmoid(leps), valid.float(), **(erase_kw or {})).sum() / 100
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            nl, pen = nll(); out[sl] = (-nl - prior * pen).numpy()
            if erase or ret_mu: mu = model()
            if erase: oute[sl] = erase_marginal(x, mu, bg, torch.exp(lsig), torch.sigmoid(leps), valid.float(), **(erase_kw or {})).numpy()
            if ret_mu: MU[sl] = mu.numpy()
            for k, v in dict(sig=torch.exp(lsig), blur=bl, scale=torch.exp(ls), ang=ang * 180 / math.pi, tx=tx, ty=ty, shear=shr,
                             eps=torch.sigmoid(leps), fg=fg, bg=bg, aniso=torch.exp(lan)).items():
                PAR.setdefault(k, []).append(v.detach().numpy().copy())
    PAR = {k: np.concatenate(v) for k, v in PAR.items()}
    if erase: PAR['erase'] = oute
    return (out, PAR, MU) if ret_mu else (out, PAR)
