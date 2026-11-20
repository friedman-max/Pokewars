"""tmpl8: refine8 = tmpl7_lib.refine7 with an ANTIALIASED renderer: the warped silhouette is rendered on a q x q supersampled
grid (bilinear from the 96-px mask) and box-averaged to 32 px (generator integrates over the output pixel; tmpl8_clean.py: +40 nats
per clean image, edge residual variance 1.66 -> 1.07 sigma^2). q=1 reproduces refine7. Original refine7 doc:
tmpl7: refine7 = tmpl6_lib.refine6 (edge-jitter variance + in-fit erasure marginal) plus in-fit pose priors from the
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
from tmpl7_lib import ss_pen
torch.set_num_threads(int(os.environ.get('NT', '2')))


def refine8(X, img_idx, S, masks, steps=100, chunk=1024, prior=1.0, ret_mu=False, kap=0.25, q=4, pf=0, emarg=True, ewarm=0.34, ekw=None,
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
        if pf: mk = F.avg_pool2d(mk, 3, 1, 1)   # box prefilter (~ output-pixel footprint at scale 1) instead of supersampling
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
            ll, pen, e, mu = terms(True, ekw, ssw > 0); out[sl] = (ll - prior * pen).numpy(); oute[sl] = e.numpy()
            if ret_mu: MU[sl] = mu.numpy()
            for k, v in dict(sig=torch.exp(lsig), blur=bl, scale=torch.exp(ls), ang=ang * 180 / math.pi, tx=tx, ty=ty, shear=shr,
                             eps=torch.sigmoid(leps), fg=fg, bg=bg, aniso=torch.exp(lan)).items():
                PAR.setdefault(k, []).append(v.detach().numpy().copy())
    PAR = {k: np.concatenate(v) for k, v in PAR.items()}; PAR['erase'] = oute
    return (out, PAR, MU) if ret_mu else (out, PAR)


def variants8():
    """(cv_new, M): per class the tmpl8 mask variants NOT in the tmpl5 set (Gen I/II game-version sprites, tmpl8_masks.py),
    and the tmpl8 masks (V8,96,96) uint8 (tmpl5 masks are a prefix, so tmpl5 starts index it unchanged)."""
    import json
    R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    A = os.path.join(R, 'out', 'provenance', 'assets'); A5 = os.path.join(R, 'out', 'tmpl5', 'assets'); A8 = os.environ.get('A8', os.path.join(R, 'out', 'tmpl8', 'assets'))
    c2d = np.load(os.path.join(A, 'class_to_dex_checked.npy'))
    sp5 = {int(k): set(v) for k, v in json.load(open(os.path.join(A5, 'species_variants.json'))).items()}
    sp8 = {int(k): v for k, v in json.load(open(os.path.join(A8, 'species_variants.json'))).items()}
    cv = [[v for v in sp8.get(int(c2d[c]), []) if v not in sp5.get(int(c2d[c]), set())] for c in range(1025)]
    return cv, np.load(os.path.join(A8, 'masks.npz'))['masks']


def vkind8():
    """variant kind ids: tmpl5 kinds 0..6, version sprites 7 (front) / 8 (back)."""
    import json
    R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = json.load(open(os.path.join(os.environ.get('A8', os.path.join(R, 'out', 'tmpl8', 'assets')), 'variants_meta.json')))['meta']
    ks = {'oa': 0, 'home': 1, 'fd': 2, 'bd': 3, 'oacf': 4, 'homecf': 5, 'homef': 6}
    k = np.zeros(len(m), np.int64)
    for x in m: k[x['vid']] = ks.get(x['kind'], 7 if x['kind'].endswith('f') else 8)
    return k
