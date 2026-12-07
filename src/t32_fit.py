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
ap.add_argument('--hspd', type=int, default=0); ap.add_argument('--acat', type=int, default=0); ap.add_argument('--tcat', type=int, default=0); ap.add_argument('--tcatb', type=int, default=0); ap.add_argument('--psm2', type=int, default=0); ap.add_argument('--reassign', type=int, default=0); ap.add_argument('--h3out', default=''); ap.add_argument('--h3', default=''); ap.add_argument('--h3k', type=int, default=3); ap.add_argument('--wx', type=int, default=0); ap.add_argument('--spo', type=int, default=0); ap.add_argument('--wk', type=int, default=0); ap.add_argument('--wfree', type=int, default=1); ap.add_argument('--psm', type=float, default=-1); ap.add_argument('--slr', type=float, default=0.01); ap.add_argument('--skip', default=''); ap.add_argument('--fold', type=int, default=-1); ap.add_argument('--K', type=int, default=5)   # t25: drop fold k of the training rows (OOF fits)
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
if g.psm >= 0: par('lsm', 0., (N, 6))
if g.spo: par('lspo', 0.)
if g.hspd: par('hsp1', 0.); par('hsp2', 0.)
SPEC_T = torch.zeros(19, dtype=torch.long); SPEC_T[[10, 11, 12, 13, 14, 15, 16, 17]] = 1   # gen1-3 special types
DMUL = None; CHIP = None; DRAW = None
if g.h3:   # t32: hidden tier factor (K classes): per-class log multipliers on damage dealt, damage taken, HP, speed
    H3 = T(np.load(g.h3), torch.long); par('h3a', 0., (g.h3k,)); par('h3d', 0., (g.h3k,)); par('h3h', 0., (g.h3k,)); par('h3s', 0., (g.h3k,))
if g.wx:   # t32 weather v2: states none, sun, rain, sand, hail
    par('wl2', 0., (5,)); P['wl2'].data[:] = torch.tensor(np.log([.4, .15, .15, .15, .15]))
    par('lsf', np.log(1.5)); par('lsw', np.log(0.5)); par('lrw', np.log(1.5)); par('lrf', np.log(0.5))
    par('lsd', np.log(1.5)); par('lsc', np.log(1 / 16)); par('lhd', 0.); par('lhc', np.log(1 / 16))
    isty = lambda ty: T(((t1 == ty) | (t2 == ty)).astype(float))
    ROCK, GROUND, STEEL, ICE = isty(6), isty(5), isty(9), isty(15)
    SANDIMM = ((ROCK + GROUND + STEEL) > 0).double()
WM = None   # t32: per-battle random environment (weather): K states, each a (19,) log multiplier on attack-type damage
if g.wk:
    par('wl', 0., (g.wk + 1,)); par('wlm', 0., (g.wk, 19))
    if g.wk >= 2:   # init: sun (fire x1.5, water x0.5), rain (water x1.5, fire x0.5)
        P['wlm'].data[0, 10] = np.log(1.5); P['wlm'].data[0, 11] = np.log(0.5); P['wlm'].data[1, 11] = np.log(1.5); P['wlm'].data[1, 10] = np.log(0.5)
    if g.wk > 2: P['wlm'].data[2:] = torch.randn(g.wk - 2, 19, dtype=torch.float64) * 0.1   # t32: per-species log stat multipliers (hp,atk,def,spa,spd,spe)
if g.pmv: par('lpm', 0., (N, 3))
if g.corr:
    par('emb', 0., (N, g.corr)); P['emb'].data = torch.randn(N, g.corr, dtype=torch.float64) * 0.1
    CM = torch.nn.Sequential(torch.nn.Linear(2 * g.corr, 128), torch.nn.GELU(), torch.nn.Linear(128, 1)).double()
    torch.nn.init.zeros_(CM[2].weight); torch.nn.init.zeros_(CM[2].bias)
    for i_, p_ in enumerate(CM.parameters()): P['cm%d' % i_] = p_   # per-species log power multipliers: type1 move, type2 move, backup   # per-species additive stat offsets (stat points), L2 weight g.pst        # per-stat scale exponent tweaks (At, De, Sa, Sd, HP)
xl = torch.full((g.NX + 1,), -8.0, dtype=torch.float64)
xl[26:34] = 0.0; xl[0] = -1.0
NXG = {'': 1, 'dual': 2, 'eff': 3, 'cat': 2, 'bk': 2, 'spd': 5, 'hp': 4, 'aspd': 5, 'aty': 3}[g.xg]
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
    smul = torch.exp(P['lsm']) if g.psm >= 0 else torch.ones(N, 6, dtype=torch.float64)
    if g.psm >= 0 and g.psm2: L_ = P['lsm']; smul = torch.exp(torch.stack([L_[:, 0], L_[:, 1], torch.zeros_like(L_[:, 0]), L_[:, 1], torch.zeros_like(L_[:, 0]), L_[:, 5]], 1))
    stat = lambda k: ((2 * St[:, k] + P['cs'] - 5) * Lv / 100 + 5 + off[:, k]) * smul[:, k]
    HP = ((2 * St[:, 0] * torch.exp(P['lhpk']) + P['ch'] - 110) * Lv / 100 + Lv + 10 + off[:, 0]) * smul[:, 0]
    lvx = (2 * Lv[x] / 5 + 2) / 42
    At, De, Sa, Sd = stat(1), stat(2), stat(3), stat(4)
    cands = []
    for si, kt in enumerate((t1t[x], t2t[x])):
        e = chart(kt, z)
        if WM is not None: e = e * torch.exp(WM[kt])
        Pk = torch.exp(P['lP'][kt] if g.ptype else P['lP'])
        if g.pmv: Pk = Pk * torch.exp(P['lpm'][x, si])
        for ci, (A, D) in enumerate(((At, De), (Sa, Sd))):
            if DMUL is not None: D = D * DMUL[:, ci]
            pw = Pk * (torch.exp(P['lcat'][kt, ci]) if g.catk else 1)
            d = (42 * lvx * pw * A[x] / D[z] / 50 + P['c2']) * torch.exp(P['lstab']) * e
            if g.dtype: d = d * torch.exp(P['ldef'][t1t[z]])
            ok_ = kt > 0
            if g.tcat: ok_ = ok_ & (SPEC_T[kt] == ci)
            if g.acat: ok_ = ok_ & ((Sa[x] > At[x]).long() == ci)
            cands.append(torch.where(ok_, d, torch.full_like(d, -1.0)))
    Pb = torch.exp(P['lbk']) * torch.exp(P['lP'][1] if g.ptype else P['lP'])
    if g.pmv: Pb = Pb * torch.exp(P['lpm'][x, 2])
    bc = [(42 * lvx * Pb * A[x] / (D[z] * (DMUL[z, ci_] if DMUL is not None else 1)) / 50 + P['c2']) for ci_, (A, D) in enumerate(((At, De), (Sa, Sd)))]
    if g.tcatb: bc[1] = torch.full_like(bc[1], -1.0)
    if g.acat: bc = [torch.where((Sa[x] > At[x]).long() == ci_, bc[ci_], torch.full_like(bc[ci_], -1.0)) for ci_ in range(2)]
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
    elif g.xg == 'aspd':
        qs = T(np.quantile(S[:, 5], [0.2, 0.4, 0.6, 0.8])); grp = (St[x, 5][:, None] > qs[None]).long().sum(1)
    elif g.xg == 'aty':   # attacker fire/water vs other: 0 other, 1 fire, 2 water
        grp = torch.where((t1t[x] == 10) | (t2t[x] == 10), 1, torch.where((t1t[x] == 11) | (t2t[x] == 11), 2, 0)).long()
    elif g.xg == 'hp':
        hz = St[z, 0]; grp = (hz > 50).long() + (hz > 70).long() + (hz > 90).long()
    else: grp = torch.zeros(len(x), dtype=torch.long)
    return dm, HP[z], grp

Sp = 2 * S[:, 5] + 36
def forward(ii, G):
    global WM, DMUL, CHIP
    if g.wx:
        pw = torch.softmax(P['wl2'], 0); z0 = torch.zeros(19, dtype=torch.float64)
        out = pw[0] * forward1(ii, G)
        WM = z0.clone(); WM = WM.index_put((torch.tensor([10, 11]),), torch.stack([P['lsf'], P['lsw']])); out = out + pw[1] * forward1(ii, G)
        WM = z0.clone(); WM = WM.index_put((torch.tensor([11, 10]),), torch.stack([P['lrw'], P['lrf']])); out = out + pw[2] * forward1(ii, G)
        WM = None
        DMUL = torch.stack([torch.ones(N, dtype=torch.float64), torch.exp(P['lsd'] * ROCK)], 1); CHIP = torch.exp(P['lsc']) * (1 - SANDIMM)
        out = out + pw[3] * forward1(ii, G)
        DMUL = torch.stack([torch.exp(P['lhd'] * ICE), torch.ones(N, dtype=torch.float64)], 1); CHIP = torch.exp(P['lhc']) * (1 - ICE)
        out = out + pw[4] * forward1(ii, G)
        DMUL = None; CHIP = None
        return out
    if not g.wk: return forward1(ii, G)
    pw = torch.softmax(P['wl'], 0); WM = None; out = pw[0] * forward1(ii, G)
    for k in range(g.wk):
        WM = P['wlm'][k]; out = out + pw[k + 1] * forward1(ii, G)
    WM = None; return out
def forward1(ii, G):
    x, z = T(a[ii], torch.long), T(b[ii], torch.long)
    dd = (HIDt[z] - HIDt[x]) % 5
    h1, h2 = torch.exp(P['lh1']), torch.exp(P['lh2'])
    h3, h4 = (torch.exp(P['lh3']), torch.exp(P['lh4'])) if g.h4 else (1 / h2, 1 / h1)
    hv = torch.stack([torch.ones((), dtype=torch.float64), h1, h2, h3, h4])[dd]
    da, HPb, ga = side(x, z); db, HPa, gb = side(z, x)
    da = da * hv; db = db / hv
    if g.h3:
        cx, cz = H3[x], H3[z]
        da = da * torch.exp(P['h3a'][cx] - P['h3d'][cz]); db = db * torch.exp(P['h3a'][cz] - P['h3d'][cx])
        HPb = HPb * torch.exp(P['h3h'][cz]); HPa = HPa * torch.exp(P['h3h'][cx])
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
    if g.fsm and not (g.pst or g.plev): fi = torch.sigmoid(torch.exp(P['lsk']) * ((torch.log((2 * St[x, 5] + 36 * torch.exp(P['lspo'])).clamp_min(1) / (2 * St[z, 5] + 36 * torch.exp(P['lspo'])).clamp_min(1)) if g.spo else T(np.log(Sp[a[ii]] / Sp[b[ii]]))) + ((P['lsm'][x, 5] - P['lsm'][z, 5]) if g.psm >= 0 else 0)))
    if g.h3: fi = torch.sigmoid(torch.logit(fi.clamp(1e-6, 1 - 1e-6)) + torch.exp(P['lsk']) * (P['h3s'][H3[x]] - P['h3s'][H3[z]]))
    if g.hspd: fi = torch.sigmoid(torch.logit(fi.clamp(1e-6, 1 - 1e-6)) + torch.stack([torch.zeros((), dtype=torch.float64), P['hsp1'], P['hsp2'], -P['hsp2'], -P['hsp1']])[dd])
    if g.pfirst:
        pf = torch.sigmoid(P['pf']); fi = torch.where(fi == 1, pf, torch.where(fi == 0, 1 - pf, fi))
    def cdfN(h, gr):
        xg = (h / STEP).clamp(0, NG - 1.001); i0 = xg.floor().long(); f = (xg - i0)[:, None]
        return G[gr, :, i0] * (1 - f) + G[gr, :, i0 + 1] * f
    if CHIP is not None: return race_chip(ha, hb, ga, gb, CHIP[x], CHIP[z], fi, G)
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

def race_chip(ha, hb, ga, gb, ca, cb, fi, G):
    """KO race with end-of-turn chip damage (fraction of max HP): ca chip on a, cb on b. Both dying at end of the same turn = draw."""
    n = torch.arange(NMAX + 1, dtype=torch.float64)[None]
    NG1 = NMAX + 1; Gf = G.reshape(-1)
    def P_ge(h, gr, frac):   # P(S_n >= h*frac_n), frac (rows, NMAX+1)
        xg = (h[:, None] * frac / STEP).clamp(0, NG - 1.001); i0 = xg.floor().long(); f = xg - i0
        base = gr[:, None] * NG1 * NG + torch.arange(NG1)[None] * NG
        return Gf[base + i0] * (1 - f) + Gf[base + i0 + 1] * f
    Am = P_ge(ha, ga, (1 - (n - 1) * cb[:, None]).clamp_min(0)); Ae = P_ge(ha, ga, (1 - n * cb[:, None]).clamp_min(0))
    Bm = P_ge(hb, gb, (1 - (n - 1) * ca[:, None]).clamp_min(0)); Be = P_ge(hb, gb, (1 - n * ca[:, None]).clamp_min(0))
    Am[:, 0] = 0; Ae[:, 0] = 0; Bm[:, 0] = 0; Be[:, 0] = 0
    Ae = torch.maximum(Ae, Am); Be = torch.maximum(Be, Bm)
    Aep = torch.cat([torch.zeros_like(Ae[:, :1]), Ae[:, :-1]], 1); Bep = torch.cat([torch.zeros_like(Be[:, :1]), Be[:, :-1]], 1)
    pm = (Am - Aep).clamp_min(0); pe = (Ae - Am).clamp_min(0)
    f_ = fi[:, None]
    w = (pm * (f_ * (1 - Bep) + (1 - f_) * (1 - Bm)) + pe * ((1 - Be) + 0.5 * (Be - Bm))).sum(1)
    global DRAW
    DRAW = (pe * (Be - Bm)).sum(1).detach()
    tail = (1 - Ae[:, -1]) * (1 - Be[:, -1])
    return (w + 0.5 * tail).clamp(1e-6, 1 - 1e-6)

Y = T(y)
def lossf(p, yy):
    if g.loss == 'mse': return ((p - yy) ** 2).mean()
    return -(yy * torch.log(p) + (1 - yy) * torch.log(1 - p)).mean()
opt = torch.optim.Adam([{'params': [v for k_, v in P.items() if k_ != 'lsm']}] + ([{'params': [P['lsm']], 'lr': g.slr}] if g.psm >= 0 else []), lr=g.lr)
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
    if g.psm > 0: l = l + g.psm * (P['lsm'] ** 2).mean()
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
        if k == 'lsm':
            dv = P[k].detach().numpy(); np.save((g.out or 'x') + '_lsm.npy', dv); print('lsm sd', dv.std(0).round(3), 'pctl', np.percentile(dv, [1, 10, 50, 90, 99], 0).round(3).tolist()); continue
        if k == 'dst':
            dv = P[k].detach().numpy(); print('dst mean', dv.mean(0).round(2), 'sd', dv.std(0).round(2), 'pctl', np.percentile(dv, [1, 10, 50, 90, 99], 0).round(1).tolist()); continue
        if k == 'wl2': print('weather2 probs', torch.softmax(P['wl2'], 0).numpy().round(3).tolist()); continue
        if k == 'wl': print('weather probs', torch.softmax(P['wl'], 0).numpy().round(3).tolist()); continue
        if k != 'xl': print(k, np.round(P[k].detach().numpy(), 4).tolist())
if g.reassign and g.h3:
    global_tr = tr
    for rr in range(g.reassign):
        rs = np.random.RandomState(100 + rr); half = rs.rand(N) < 0.5; nchg = 0
        for hf in (half, ~half):
            hfT = T(hf, torch.bool)
            sel = global_tr[hf[a[global_tr]] ^ hf[b[global_tr]]]   # rows with exactly one species in this half
            cur = H3.clone(); err = np.zeros((g.h3k, N))
            for k in range(g.h3k):
                H3 = torch.where(hfT, torch.full_like(cur, k), cur)
                pk_ = evaluate(sel); e_ = (pk_ - y[sel]) ** 2
                sp_ = np.where(hf[a[sel]], a[sel], b[sel]); err[k] = np.bincount(sp_, e_, N)
            new = err.argmin(0); curn = cur.numpy(); upd = np.where(hf, new, curn)
            nchg += int((upd != curn).sum()); H3 = T(upd, torch.long)
        pv = evaluate(va); print('reassign round', rr, 'changed', nchg, 'val %.4f' % (np.sqrt(np.mean((pv - y[va]) ** 2)) * 10), 'counts', np.bincount(H3.numpy(), minlength=g.h3k).tolist(), flush=True)
    if g.h3out: np.save(g.h3out, H3.numpy())
if g.out:
    torch.save({k: v.detach() for k, v in P.items()}, g.out + '.pt')
    pv = evaluate(np.arange(len(a))); np.save(g.out + '_lab.npy', pv)
if g.matout:
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); a, b = I.ravel(), J.ravel()
    np.save(g.matout, (evaluate(np.arange(N * N)) * 10).reshape(N, N).astype(np.float32)); print('saved matrix', g.matout)
