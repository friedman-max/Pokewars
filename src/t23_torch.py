"""t23: differentiable generator model (torch). Structural params (per-attack-type power, STAB, typeless backup power,
hidden multipliers, stat constants) + nonparametric per-hit damage pmf X (grid step 1/32) fitted by Adam on labeled rows.
python -I src/t23_torch.py --steps 600 --out out/t23/tf1 [--ptype 1] [--spec ...]"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
import torch
ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=600); ap.add_argument('--lr', type=float, default=0.03)
ap.add_argument('--ptype', type=int, default=1); ap.add_argument('--out', default='')
ap.add_argument('--val', type=int, default=1); ap.add_argument('--NX', type=int, default=96)
ap.add_argument('--loss', default='mse'); ap.add_argument('--init', default='')
ap.add_argument('--threads', type=int, default=4); ap.add_argument('--hpk', type=int, default=0)
ap.add_argument('--dtype', type=int, default=0); ap.add_argument('--im', type=int, default=0)
ap.add_argument('--bkcat', default='max'); ap.add_argument('--h4', type=int, default=0); ap.add_argument('--pfirst', type=int, default=0)
ap.add_argument('--catk', type=int, default=0); ap.add_argument('--sel', default='max'); ap.add_argument('--tau', type=float, default=0.0)
ap.add_argument('--pst', type=float, default=0); ap.add_argument('--sptau', type=float, default=1.0); ap.add_argument('--plev', type=float, default=0); ap.add_argument('--L0', type=float, default=100); ap.add_argument('--xg', default=''); ap.add_argument('--atb', type=float, default=-1); ap.add_argument('--atau', type=float, default=0.05); ap.add_argument('--fsm', type=float, default=0); ap.add_argument('--matout', default=''); ap.add_argument('--pmv', type=float, default=0); ap.add_argument('--corr', type=int, default=0); ap.add_argument('--creg', type=float, default=1e-4); ap.add_argument('--chart', type=int, default=0); ap.add_argument('--stp', type=int, default=0)
ap.add_argument('--skip', default=''); ap.add_argument('--fold', type=int, default=-1); ap.add_argument('--K', type=int, default=5)   # t25: drop fold k of the training rows (OOF fits)
g = ap.parse_args(); torch.set_num_threads(g.threads)
T = lambda v, dt=torch.float64: torch.tensor(np.asarray(v), dtype=dt)
STEP = 1 / 32; HMAX = 128; NG = int(HMAX / STEP) + 1; NMAX = 160; LF = 1 << int(np.ceil(np.log2(NG + g.NX + 2)))
a, b, y = labeled()
idx = np.random.RandomState(0).permutation(len(a)); va = idx[:15000]; tr = idx[15000:] if g.val else idx
if g.fold >= 0: tr = tr[np.random.RandomState(7).permutation(len(tr)) % g.K != g.fold]; print('fold', g.fold, 'of', g.K, 'train rows', len(tr), flush=True)
St = T(S)
t1t, t2t = T(t1, torch.long), T(t2, torch.long)
Et = T(E)
HIDt = T(HID, torch.long)
P = {}
def par(name, val, shape=()):
    P[name] = torch.nn.Parameter(torch.full(shape, float(val), dtype=torch.float64) if shape else torch.tensor(float(val), dtype=torch.float64)); return P[name]
par('lP', np.log(30), (19,) if g.ptype else ())
par('lstab', np.log(1.5)); par('lbk', np.log(0.62)); par('lh1', np.log(1.6)); par('lh2', np.log(1.6))
par('cs', 36.); par('ch', 141.); par('c2', 2.); par('lhpk', 0.)
if g.h4: par('lh3', np.log(1.6)); par('lh4', np.log(1.6))
if g.im: par('lim', np.log(0.05))
if g.pfirst: par('pf', 3.0)
if g.fsm: par('lsk', np.log(g.fsm))   # P(a first) = sigmoid(k log(Sp_a/Sp_b))
if g.atb >= 0: par('gam', g.atb)   # action-rate exponent: b acts (Sp_b/Sp_a)^gam times per a action (0 = alternate turns)
if g.catk: par('lcat', 0., (19, 2))   # per type x category power factor
if g.dtype: par('ldef', 0., (19,))    # per defender-type damage factor
if g.chart: par('lch', 0., (19, 19))  # free log-correction of the type chart (attack type x defender type)
if g.stp: par('lsp', 0., (5,))
if g.plev: par('dlev', 0., (N,))   # per-species level offset (levels), L2 weight g.plev
if g.pst: par('dst', 0., (N, 6))
if g.pmv: par('lpm', 0., (N, 3))
if g.corr:
    par('emb', 0., (N, g.corr)); P['emb'].data = torch.randn(N, g.corr, dtype=torch.float64) * 0.1
    CM = torch.nn.Sequential(torch.nn.Linear(2 * g.corr, 128), torch.nn.GELU(), torch.nn.Linear(128, 1)).double()
    torch.nn.init.zeros_(CM[2].weight); torch.nn.init.zeros_(CM[2].bias)
    for i_, p_ in enumerate(CM.parameters()): P['cm%d' % i_] = p_   # per-species log power multipliers: type1 move, type2 move, backup   # per-species additive stat offsets (stat points), L2 weight g.pst        # per-stat scale exponent tweaks (At, De, Sa, Sd, HP)
xl = torch.full((g.NX + 1,), -8.0, dtype=torch.float64)
xl[26:34] = 0.0; xl[0] = -1.0
NXG = {'': 1, 'dual': 2, 'eff': 3, 'cat': 2, 'bk': 2, 'spd': 5, 'hp': 4}[g.xg]
par('xl', 0., (NXG, g.NX + 1)); P['xl'].data = xl[None].repeat(NXG, 1)
if g.init:
    z = torch.load(g.init)
    for k, v in z.items():
        if k in g.skip.split(','): continue
        if k in P and P[k].shape == v.shape: P[k].data = v.clone()
        elif k in P and k == 'lP' and v.dim() == 0: P[k].data[:] = v
        elif k == 'xl' and k in P:
            v = v if v.dim() == 2 else v[None]; n = min(v.shape[1], P[k].shape[1]); P[k].data[:] = -30; P[k].data[:, :n] = v[0 if v.shape[0] != P[k].shape[0] else slice(None), :n]

def gtab():
    return torch.stack([gtab1(P['xl'][j]) for j in range(P['xl'].shape[0])]), torch.softmax(P['xl'], 1)
def gtab1(xlj):
    px = torch.softmax(xlj, 0)
    fx = torch.fft.rfft(px, LF); cur = torch.zeros(NG, dtype=torch.float64); cur[0] = 1
    rows = [(torch.arange(NG) == 0).double()]
    for n in range(1, NMAX + 1):
        cur = torch.fft.irfft(torch.fft.rfft(cur, LF) * fx, LF)[:NG].clamp_min(0)
        cdf = torch.cumsum(cur, 0)
        rows.append(torch.cat([torch.ones(1, dtype=torch.float64), 1 - cdf[:-1]]))
    return torch.stack(rows).clamp(0, 1)

def chart(k, z):
    e = Et[k, t1t[z]] * torch.where(t2t[z] > 0, Et[k, t2t[z]], torch.ones_like(Et[k, t2t[z]]))
    if g.chart:
        c = P['lch'][k, t1t[z]] + torch.where(t2t[z] > 0, P['lch'][k, t2t[z]], torch.zeros_like(e))
        e = e * torch.exp(c)
    if g.im:
        imm = (Et[k, t1t[z]] == 0) | ((t2t[z] > 0) & (Et[k, t2t[z]] == 0))
        e = torch.where(imm, torch.exp(P['lim']), e)
    return e

def side(x, z):
    """damage per hit (pre-noise) of x attacking z and HP of z."""
    sk = torch.exp(P['lsp']) if g.stp else torch.ones(5, dtype=torch.float64)
    off = P['dst'] if g.pst else torch.zeros(N, 6, dtype=torch.float64)
    Lv = (g.L0 + P['dlev']) if g.plev else torch.full((N,), g.L0, dtype=torch.float64)
    stat = lambda k: (2 * St[:, k] + P['cs'] - 5) * Lv / 100 + 5 + off[:, k]
    HP = ((2 * St[:, 0] * torch.exp(P['lhpk']) + P['ch'] - 110) * Lv / 100 + Lv + 10 + off[:, 0])
    lvx = (2 * Lv[x] / 5 + 2) / 42
    At, De, Sa, Sd = stat(1), stat(2), stat(3), stat(4)
    cands = []
    for si, kt in enumerate((t1t[x], t2t[x])):
        e = chart(kt, z)
        Pk = torch.exp(P['lP'][kt] if g.ptype else P['lP'])
        if g.pmv: Pk = Pk * torch.exp(P['lpm'][x, si])
        for ci, (A, D) in enumerate(((At, De), (Sa, Sd))):
            pw = Pk * (torch.exp(P['lcat'][kt, ci]) if g.catk else 1)
            d = (42 * lvx * pw * A[x] / D[z] / 50 + P['c2']) * torch.exp(P['lstab']) * e
            if g.dtype: d = d * torch.exp(P['ldef'][t1t[z]])
            cands.append(torch.where(kt > 0, d, torch.full_like(d, -1.0)))
    Pb = torch.exp(P['lbk']) * torch.exp(P['lP'][1] if g.ptype else P['lP'])
    if g.pmv: Pb = Pb * torch.exp(P['lpm'][x, 2])
    bc = [(42 * lvx * Pb * A[x] / D[z] / 50 + P['c2']) for A, D in ((At, De), (Sa, Sd))]
    cands += bc
    C = torch.stack(cands, 1)
    if g.tau > 0: dm = g.tau * torch.logsumexp(C / g.tau, 1)
    else: dm = C.max(1).values
    am = C.argmax(1)
    if g.xg == 'dual': grp = (t2t[x] > 0).long()
    elif g.xg == 'eff':
        e = torch.stack([chart(t1t[x], z), torch.where(t2t[x] > 0, chart(t2t[x], z), torch.zeros_like(dm))], 1).max(1).values
        grp = (e >= 2).long() * 2 + ((e >= 1) & (e < 2)).long()
    elif g.xg == 'cat': grp = (am % 2).long()
    elif g.xg == 'bk': grp = (am >= C.shape[1] - 2).long()
    elif g.xg == 'spd':
        lr_ = torch.log(T(Sp)[x] / T(Sp)[z]); grp = (lr_ > -0.3).long() + (lr_ > -0.1).long() + (lr_ > 0.1).long() + (lr_ > 0.3).long()
    elif g.xg == 'hp':
        hz = St[z, 0]; grp = (hz > 50).long() + (hz > 70).long() + (hz > 90).long()
    else: grp = torch.zeros(len(x), dtype=torch.long)
    return dm, HP[z], grp

Sp = 2 * S[:, 5] + 36
def forward(ii, G):
    x, z = T(a[ii], torch.long), T(b[ii], torch.long)
    dd = (HIDt[z] - HIDt[x]) % 5
    h1, h2 = torch.exp(P['lh1']), torch.exp(P['lh2'])
    h3, h4 = (torch.exp(P['lh3']), torch.exp(P['lh4'])) if g.h4 else (1 / h2, 1 / h1)
    hv = torch.stack([torch.ones((), dtype=torch.float64), h1, h2, h3, h4])[dd]
    da, HPb, ga = side(x, z); db, HPa, gb = side(z, x)
    da = da * hv; db = db / hv
    if g.corr:
        da = da * torch.exp(CM(torch.cat([P['emb'][x], P['emb'][z]], 1)).squeeze(1))
        db = db * torch.exp(CM(torch.cat([P['emb'][z], P['emb'][x]], 1)).squeeze(1))
    ha = HPb / da.clamp_min(1e-6); hb = HPa / db.clamp_min(1e-6)
    if g.pst or g.plev:
        SpT = (T(Sp) - 5) * ((g.L0 + P['dlev']) / 100 if g.plev else 1) + 5 + (P['dst'][:, 5] if g.pst else 0); fi = torch.sigmoid((SpT[x] - SpT[z]) / g.sptau)
        if g.fsm: fi = torch.sigmoid(torch.exp(P['lsk']) * torch.log(SpT[x] / SpT[z]))
    else:
        sa, sb = Sp[a[ii]], Sp[b[ii]]
        fi = T(np.where(sa > sb, 1., np.where(sa < sb, 0., .5)))
    if g.fsm and not (g.pst or g.plev): fi = torch.sigmoid(torch.exp(P['lsk']) * T(np.log(Sp[a[ii]] / Sp[b[ii]])))
    if g.pfirst:
        pf = torch.sigmoid(P['pf']); fi = torch.where(fi == 1, pf, torch.where(fi == 0, 1 - pf, fi))
    def cdfN(h, gr):
        xg = (h / STEP).clamp(0, NG - 1.001); i0 = xg.floor().long(); f = (xg - i0)[:, None]
        return G[gr, :, i0] * (1 - f) + G[gr, :, i0 + 1] * f
    Ca, Cb = cdfN(ha, ga), cdfN(hb, gb)
    pa = torch.diff(Ca, dim=1, prepend=torch.zeros(len(ii), 1, dtype=torch.float64))
    tail = (1 - Ca[:, -1]) * (1 - Cb[:, -1])
    if g.atb >= 0:
        if g.pst or g.plev: spa, spb = SpT[x], SpT[z]
        else: spa, spb = T(Sp[a[ii]]), T(Sp[b[ii]])
        rho = torch.exp(P['gam'] * torch.log(spb / spa))          # b actions per a action
        nn_ = torch.arange(NMAX + 1, dtype=torch.float64)[None]
        mm = (nn_ * rho[:, None]).clamp(max=NMAX - 1)
        j = torch.round(mm); dl = mm - j; jl = j.long()
        Cpad = torch.cat([torch.zeros(len(ii), 1, dtype=torch.float64), Cb], 1)   # Cpad[k+1] = P(Nb<=k)
        Cj = torch.gather(Cpad, 1, jl + 1); Cjm = torch.gather(Cpad, 1, jl)
        lf = torch.logit(fi.clamp(1e-4, 1 - 1e-4))[:, None]
        Q = (1 - Cj) + (Cj - Cjm) * torch.sigmoid(-dl / g.atau + lf)
        w = (pa * Q).sum(1)
        return (w + 0.5 * tail).clamp(1e-6, 1 - 1e-6)
    Sge = 1 - torch.cat([torch.zeros(len(ii), 1, dtype=torch.float64), Cb[:, :-1]], 1); Sgt = 1 - Cb
    w1 = (pa * Sge).sum(1); w0 = (pa * Sgt).sum(1)
    return (fi * w1 + (1 - fi) * w0 + 0.5 * tail).clamp(1e-6, 1 - 1e-6)

Y = T(y)
def lossf(p, yy):
    if g.loss == 'mse': return ((p - yy) ** 2).mean()
    return -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p)).mean()
opt = torch.optim.Adam(list(P.values()), lr=g.lr)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, g.steps)
rng = np.random.RandomState(1); t0 = time.time()
def evaluate(ii):
    with torch.no_grad():
        G, px = gtab(); out = np.concatenate([forward(ii[k:k + 30000], G).numpy() for k in range(0, len(ii), 30000)])
    return out
for st in range(g.steps):
    bi = rng.choice(tr, 30000, replace=False)
    G, px = gtab(); p = forward(bi, G); l = lossf(p, Y[bi])
    if g.pst: l = l + g.pst * (P['dst'] ** 2).mean()
    if g.plev: l = l + g.plev * (P['dlev'] ** 2).mean()
    if g.pmv: l = l + g.pmv * (P['lpm'] ** 2).mean()
    if g.corr: l = l + g.creg * (P['emb'] ** 2).mean()
    opt.zero_grad(); l.backward(); opt.step(); sched.step()
    if st % 100 == 99 or st == g.steps - 1:
        pv = evaluate(va); pt = evaluate(tr[:30000])
        print(st, 'loss %.5f' % l.item(), 'tr30k %.4f' % (np.sqrt(np.mean((pt - y[tr[:30000]]) ** 2)) * 10), 'val %.4f' % (np.sqrt(np.mean((pv - y[va]) ** 2)) * 10),
              'acc %.4f' % np.mean((pv > .5) == (y[va] > .5)), '%ds' % (time.time() - t0), flush=True)
with torch.no_grad():
    for pxj in torch.softmax(P['xl'], 1).numpy():
        print('X pmf (grid/32), mass>3e-3:', {i: round(float(v), 3) for i, v in enumerate(pxj) if v > 3e-3})
        print('mean X', (pxj * np.arange(len(pxj)) * STEP).sum())
    for k in P:
        if k.startswith('cm') or k == 'emb': continue
        if k == 'lpm':
            dv = P[k].detach().numpy(); print('lpm sd', dv.std(0).round(3), 'pctl', np.percentile(dv, [1, 10, 50, 90, 99], 0).round(2).tolist()); continue
        if k == 'dlev':
            dv = P[k].detach().numpy(); print('dlev sd', dv.std().round(2), 'pctl', np.percentile(dv, [0, 1, 10, 50, 90, 99, 100]).round(1).tolist()); np.save((g.out or 'x') + '_dlev.npy', dv); continue
        if k == 'dst':
            dv = P[k].detach().numpy(); print('dst mean', dv.mean(0).round(2), 'sd', dv.std(0).round(2), 'pctl', np.percentile(dv, [1, 10, 50, 90, 99], 0).round(1).tolist()); continue
        if k != 'xl': print(k, np.round(P[k].detach().numpy(), 4).tolist())
if g.out:
    torch.save({k: v.detach() for k, v in P.items()}, g.out + '.pt')
    pv = evaluate(np.arange(len(a))); np.save(g.out + '_lab.npy', pv)
if g.matout:
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); a, b = I.ravel(), J.ravel()
    np.save(g.matout, (evaluate(np.arange(N * N)) * 10).reshape(N, N).astype(np.float32)); print('saved matrix', g.matout)
