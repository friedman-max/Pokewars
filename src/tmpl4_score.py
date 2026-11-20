"""tmpl4: wider coarse shift grid. tmpl2/tmpl3 coarse searched shifts +-6 px (7x7 windows of a 44-px canvas), but the
generator's tier-3 shift is U(+-7.8) px, so ~40% of tier-3 images have a shift beyond the grid on some axis and the true
pose often never reaches the top-R starts (held failure analysis: re-fitting truth with 32 diverse starts gained 10-110
nats, nearly always from starts at the +-6 grid edge). coarse4 = tmpl3_score.coarse3 (per-variant pose NMS, diverse
starts) on a CAN-px canvas with NSH x NSH shift windows (default 48 / 9 -> +-8 px, step 2).
Import this module (it imports tmpl2_score, so the +-90 deg rotation grid patch applies)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import numpy as np, torch, torch.nn.functional as F
import tmpl2_score as t2  # noqa: F401  (patches ts.ANG / ts.POSES to +-90)
import tmpl_score as ts
from tmpl3_score import refine3, prep  # noqa: F401
torch.set_num_threads(int(os.environ.get('NT', '2')))

_G = {}


def grid(can):
    if can not in _G:
        th = torch.tensor(np.array([np.c_[ts.fwd_inv(fl, a, s) * (can / 32), np.zeros(2)] for fl, a, s in ts.POSES]), dtype=torch.float32)
        _G[can] = F.affine_grid(th, (len(ts.POSES), 1, can, can), align_corners=False)
    return _G[can]


def render(mask96, can, nsh):
    """(Np*nsh*nsh, 256) centred unit-norm 16x16 templates; row = pose*nsh^2 + i*nsh + j (window offsets (i, j))."""
    m = F.grid_sample(mask96[None, None].expand(len(ts.POSES), 1, 96, 96), grid(can), align_corners=False)
    m = F.conv2d(F.pad(m, (2, 2, 2, 2), mode='replicate'), ts.K06)
    m = F.avg_pool2d(m, 2)                                     # Np,1,can/2,can/2
    assert m.shape[-1] - 15 == nsh
    t = F.unfold(m, 16).permute(0, 2, 1).reshape(-1, 256)
    t = t - t.mean(1, keepdim=True); return t / (t.norm(dim=1, keepdim=True) + 1e-6)


def decode(row, nsh):
    p, w = divmod(int(row), nsh * nsh); i, j = divmod(w, nsh); fl, a, s = ts.POSES[p]; h = nsh - 1
    return fl, a, s, h - 2 * j, h - 2 * i


def coarse4(Xi, pairs, cls_var, masks, R=16, per_var=6, can=48, nsh=9):
    x = F.avg_pool2d(torch.tensor(255 - Xi)[:, None], 2)[:, 0].reshape(len(Xi), 256)
    x = x - x.mean(1, keepdim=True); x = x / (x.norm(dim=1, keepdim=True) + 1e-6)
    pv = np.array([(q, v) for q, (n, c) in enumerate(pairs) for v in cls_var[c]])
    order = np.argsort(pv[:, 1], kind='stable'); pv = pv[order]
    NP = len(ts.POSES); nang = len(ts.ANG); nsc = len(ts.SC); W = nsh * nsh
    best = np.full((len(pv), per_var), -2.0, np.float32); brow = np.zeros((len(pv), per_var), np.int64)
    vs, st = np.unique(pv[:, 1], return_index=True); st = list(st) + [len(pv)]
    with torch.no_grad():
        for k, v in enumerate(vs):
            sl = slice(st[k], st[k + 1]); T = render(torch.tensor(masks[v], dtype=torch.float32) / 255, can, nsh)
            r = x[pairs[pv[sl, 0], 0]] @ T.T
            rp, ra = r.view(len(r), NP, W).max(2)
            rp2 = rp.view(len(r), 2, nang, nsc); rs, si = rp2.max(3)
            pad = F.pad(rs.view(-1, 1, nang), (1, 1), value=-9).view(len(r), 2, nang + 2)
            lm = (rs >= pad[..., :-2]) & (rs >= pad[..., 2:])
            sc = torch.where(lm, rs, torch.full_like(rs, -5)).view(len(r), -1)
            tv, ti = sc.topk(per_var, 1)
            f_ = ti // nang; a_ = ti % nang; s_ = si.view(len(r), -1).gather(1, ti)
            pose = (f_ * nang + a_) * nsc + s_
            best[sl] = tv.numpy(); brow[sl] = (pose * W + ra.gather(1, pose)).numpy()
    rho = np.full(len(pairs), -2.0, np.float32); starts = [[] for _ in range(len(pairs))]
    for (q, v), b, r in zip(pv, best, brow):
        rho[q] = max(rho[q], b[0]); starts[q] += [(b[j], v, r[j]) for j in range(per_var) if b[j] > -4]
    S = np.zeros((len(pairs), R, 6), np.float32)
    for q in range(len(pairs)):
        s = sorted(starts[q], key=lambda z: -z[0])[:R]; s = s + [s[0]] * (R - len(s))
        S[q] = [(v,) + decode(r, nsh) for _, v, r in s]
    return rho, S
