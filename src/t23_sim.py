"""t23: fast exact win-probability evaluator for a turn-based duel with iid per-hit damage multipliers.
Each side's hit = base * X, X ~ F (miss q, crit c x m, roll U[r0,1] or discrete 16 rolls). KO when cumulative >= HP.
Faster side moves first (tie: 50/50). P(a wins) = sum_n P(Na=n) P(Nb>=n) (a first) / P(Nb>n) (b first)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
STEP = 1 / 32; HMAX = 96; NG = int(HMAX / STEP) + 1; NMAX = 120

def xdist(q=0.0, c=0.0, m=1.5, r0=0.85, nroll=16, extra=None):
    """pmf of X on grid (index = X/STEP)."""
    p = np.zeros(NG)
    rolls = np.linspace(r0, 1, nroll) if nroll > 1 else np.array([(r0 + 1) / 2])
    for mult, pr in ((1.0, (1 - q) * (1 - c)), (m, (1 - q) * c)):
        if pr <= 0: continue
        for r in rolls:
            v = r * mult / STEP; i = int(np.floor(v)); f = v - i   # linear split keeps mean exact
            p[i] += pr * (1 - f) / len(rolls); p[i + 1] += pr * f / len(rolls)
    p[0] += q
    if extra is not None: p = extra(p)
    return p

def gtab(px):
    """G[n,k] = P(S_n >= k*STEP) for n=0..NMAX (S_0 = 0)."""
    from numpy.fft import rfft, irfft
    L = 1 << int(np.ceil(np.log2(2 * NG)))
    fx = rfft(px, L); G = np.zeros((NMAX + 1, NG)); s = np.zeros(NG); s[0] = 1; G[0] = (np.arange(NG) == 0) * 1.0
    cur = s.copy()
    for n in range(1, NMAX + 1):
        cur = irfft(rfft(cur, L) * fx, L)[:NG]; cur = np.maximum(cur, 0)
        cdf = np.cumsum(cur)  # P(S_n <= k)
        G[n, 0] = 1; G[n, 1:] = 1 - cdf[:-1]   # P(S_n >= k) = 1 - P(S_n <= k-1)
    return np.clip(G, 0, 1)

def ncdf(G, h):
    """P(N <= n) for n=0..NMAX given thresholds h (units of base); returns (len(h), NMAX+1). linear interp in h."""
    x = np.clip(h / STEP, 0, NG - 1.001); i = np.floor(x).astype(int); f = x - i
    return (G[:, i] * (1 - f) + G[:, i + 1] * f).T

def pwin(Ga, Gb, ha, hb, first):
    """first: 1 a moves first, 0 b first, 0.5 tie. ha = HP_b/base_a. Returns P(a wins)."""
    Ca = ncdf(Ga, ha); Cb = ncdf(Gb, hb)          # P(N<=n)
    pa = np.diff(Ca, axis=1, prepend=0)            # P(Na=n)
    Sb_ge = 1 - np.concatenate([np.zeros((len(hb), 1)), Cb[:, :-1]], 1)  # P(Nb>=n)
    Sb_gt = 1 - Cb                                                       # P(Nb>n)
    w1 = (pa * Sb_ge).sum(1); w0 = (pa * Sb_gt).sum(1)
    tail = 1 - Ca[:, -1]   # Na > NMAX: treat as 0.5 of remaining
    return first * w1 + (1 - first) * w0 + 0.5 * tail * (1 - Cb[:, -1])

def evalp(Ga, ha, hb, first, Gb=None, chunk=20000):
    Gb = Ga if Gb is None else Gb; out = np.zeros(len(ha))
    for k in range(0, len(ha), chunk):
        s = slice(k, k + chunk); out[s] = pwin(Ga, Gb, ha[s], hb[s], first[s])
    return out

# ---------------- parametrised generator model ----------------
DEF = dict(P=30., L=100., iv=31., stab=1.0, im=0.0, se=2.0, nve=0.5, h1=1.6, h2=1.6, hmode='sym',
           q=0.0, c=0.0, m=1.5, r0=0.85, nroll=16, sel='best', floor=0, bk=0.0, bkt=0, ev=0., spdtie=0.5, sprand=0.0, bsig=0.0, nq=5, raw=0, cs=36., ch=141., c2=2.)

def effm(k, z, pr):
    """type multiplier of attack type k vs defender z with remapped chart values."""
    def rm(v):
        return np.where(v == 0, pr['im'], np.where(v == 2, pr['se'], np.where(v == 0.5, pr['nve'], v)))
    e1 = rm(E[k, t1[z]]); e2 = np.where(t2[z] > 0, rm(E[k, t2[z]]), 1.0)
    return np.where(k > 0, e1 * e2, 0.0)

def base_dmg(x, z, pr):
    L = pr['L']; iv = pr['iv']; ev = pr['ev']
    HP = np.floor((2 * S[:, 0] + iv + ev / 4) * L / 100) + L + 10
    st = [np.floor((2 * S[:, k] + iv + ev / 4) * L / 100) + 5 for k in range(1, 6)]
    At, De, Sa, Sd, Sp = st; lv = np.floor(2 * L / 5 + 2)
    if pr['raw']:  # generic linear stats: stat = 2B + cs, HP = 2B + ch, dmg = 42 P A/D/50 + c2
        HP = 2 * S[:, 0] + pr['ch']; At, De, Sa, Sd, Sp = [2 * S[:, k] + pr['cs'] for k in range(1, 6)]; lv = 42
    c2 = pr['c2'] if pr['raw'] else 2
    cands = []
    for k in (t1[x], t2[x]):
        e = effm(k, z, pr); s = np.where((k == t1[x]) | (k == t2[x]), pr['stab'], 1.0)
        for A, D in ((At, De), (Sa, Sd)):
            if pr['floor']: d = np.floor(np.floor(lv * pr['P'] * A[x] / D[z]) / 50) + 2
            else: d = lv * pr['P'] * A[x] / D[z] / 50 + c2
            cands.append(np.where(k > 0, d * s * e, -1))
    if pr['bk'] > 0:   # backup move of relative power bk: typeless (bkt=0) or of type bkt (no STAB unless own type)
        for A, D in ((At, De), (Sa, Sd)):
            d = lv * pr['P'] * pr['bk'] * A[x] / D[z] / 50 + c2
            e = effm(np.full(len(x), pr['bkt']), z, pr) if pr['bkt'] else 1.0
            cands.append(d * e)
    C = np.array(cands)
    if pr['sel'] == 'best': dm = C.max(0)
    elif pr['sel'] == 'mean':  # mean over available (type, class) options
        v = C >= 0; dm = (C * v).sum(0) / v.sum(0)
    else: raise ValueError
    return dm, HP, Sp

def model_p(a, b, pr, d=None):
    pr = {**DEF, **pr}
    d = (HID[b] - HID[a]) % 5 if d is None else d
    hmul = np.choose(d, [1, pr['h1'], pr['h2'], 1 / pr['h2'], 1 / pr['h1']])
    da, HP, Sp = base_dmg(a, b, pr); db, _, _ = base_dmg(b, a, pr)
    if pr['hmode'] == 'sym': da = da * hmul; db = db / hmul
    elif pr['hmode'] == 'att':   # only the advantaged side gets the multiplier
        da = da * np.maximum(hmul, 1); db = db * np.maximum(1 / hmul, 1)
    elif pr['hmode'] == 'def':   # disadvantaged side deals reduced damage
        da = da * np.minimum(hmul, 1); db = db * np.minimum(1 / hmul, 1)
    ha = HP[b] / np.maximum(da, 1e-6); hb = HP[a] / np.maximum(db, 1e-6)
    first = np.where(Sp[a] > Sp[b], 1., np.where(Sp[a] < Sp[b], 0., pr['spdtie']))
    G = gtab(xdist(pr['q'], pr['c'], pr['m'], pr['r0'], int(pr['nroll'])))
    if pr['bsig'] <= 0: return evalp(G, ha, hb, first)
    xq, wq = np.polynomial.hermite_e.hermegauss(int(pr['nq'])); wq = wq / wq.sum(); out = 0
    for u, wu in zip(xq, wq):
        for v, wv in zip(xq, wq):
            out = out + wu * wv * evalp(G, ha * np.exp(pr['bsig'] * u), hb * np.exp(pr['bsig'] * v), first)
    return out

def rep(tag, p, y):
    m = y != 0.5
    acc = np.mean((p[m] > .5) == (y[m] > .5)); r = np.sqrt(np.mean((p - y) ** 2)) * 10
    print(tag, 'acc %.4f rmse %.4f' % (acc, r), flush=True); return r
