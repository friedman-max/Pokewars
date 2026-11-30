"""t23: Monte Carlo duel simulator for hypothesis tests. Per pair, each side has K move options (pre-roll damage)
and per-turn selection probabilities. Per hit: miss q, crit c (x m), roll uniform from nroll values in [r0,1]."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_sim import *

def options(x, z, pr):
    """returns opts [n,K] pre-roll damage (with STAB, type, typeless backup) and names; -1 = unavailable."""
    L = pr['L']; iv = pr['iv']
    HP = np.floor((2 * S[:, 0] + iv) * L / 100) + L + 10
    At, De, Sa, Sd, Sp = [np.floor((2 * S[:, k] + iv) * L / 100) + 5 for k in range(1, 6)]
    lv = np.floor(2 * L / 5 + 2); o = []
    for k in (t1[x], t2[x]):
        e = effm(k, z, pr)
        for A, D in ((At, De), (Sa, Sd)):
            d = lv * pr['P'] * A[x] / D[z] / 50 + 2
            if pr['floor']: d = np.floor(np.floor(lv * pr['P'] * A[x] / D[z]) / 50) + 2
            o.append(np.where(k > 0, d * pr['stab'] * e, -1))
    if pr['bk'] > 0:
        for A, D in ((At, De), (Sa, Sd)):
            o.append(lv * pr['P'] * pr['bk'] * A[x] / D[z] / 50 + 2)
    return np.array(o).T, HP, Sp

def selprobs(O, mode):
    v = O >= 0
    if mode == 'best':
        p = np.zeros_like(O); p[np.arange(len(O)), O.argmax(1)] = 1; return p
    if mode == 'rand': return v / v.sum(1, keepdims=True)
    if mode == 'randtype':  # random among own types (+backup), best category within a type
        K = O.shape[1]; p = np.zeros_like(O); n = len(O)
        groups = [[0, 1], [2, 3]] + ([[4, 5]] if K > 4 else [])
        cnt = np.zeros(n)
        for gidx in groups:
            ok = (O[:, gidx] >= 0).any(1); cnt += ok
        for gidx in groups:
            ok = (O[:, gidx] >= 0).any(1); j = np.array(gidx)[O[:, gidx].argmax(1)]
            p[np.arange(n), j] += ok / cnt
        return p
    raise ValueError(mode)

def mc(a, b, pr, nb=1024, seed=0, tmax=500):
    pr = {**DEF, **pr}; rng = np.random.default_rng(seed)
    d = (HID[b] - HID[a]) % 5
    hmul = np.choose(d, [1, pr['h1'], pr['h2'], 1 / pr['h2'], 1 / pr['h1']])
    Oa, HP, Sp = options(a, b, pr); Ob, _, _ = options(b, a, pr)
    Oa = np.where(Oa >= 0, Oa * hmul[:, None], -1); Ob = np.where(Ob >= 0, Ob / hmul[:, None], -1)
    Pa = selprobs(Oa, pr['sel']); Pb = selprobs(Ob, pr['sel'])
    n = len(a); res = np.zeros(n)
    rolls = np.linspace(pr['r0'], 1, int(pr['nroll']))
    for i0 in range(0, n, 2000):
        s = slice(i0, i0 + 2000); m = len(range(n)[s])
        ha = np.repeat(HP[a[s]], nb).astype(float); hb = np.repeat(HP[b[s]], nb).astype(float)
        oa = np.repeat(Oa[s], nb, 0); ob = np.repeat(Ob[s], nb, 0); ca = np.cumsum(np.repeat(Pa[s], nb, 0), 1); cb = np.cumsum(np.repeat(Pb[s], nb, 0), 1)
        spa = np.repeat(Sp[a[s]], nb); spb = np.repeat(Sp[b[s]], nb)
        af = np.where(spa > spb, True, np.where(spa < spb, False, rng.random(m * nb) < 0.5))
        win = np.full(m * nb, -1.0)
        def hit(o, c):
            j = (rng.random(len(o))[:, None] > c).sum(1); j = np.minimum(j, o.shape[1] - 1)
            dm = o[np.arange(len(o)), j] * rolls[rng.integers(0, len(rolls), len(o))]
            dm = dm * np.where(rng.random(len(o)) < pr['c'], pr['m'], 1) * (rng.random(len(o)) >= pr['q'])
            if pr['floor']: dm = np.floor(dm)
            return np.maximum(dm, 0)
        alive = np.arange(m * nb)
        for t in range(tmax):
            if len(alive) == 0: break
            A_ = alive; fa = af[A_]
            da = hit(oa[A_], ca[A_]); db = hit(ob[A_], cb[A_])
            # first mover hits; if target survives, it hits back
            hb_ = hb[A_] - np.where(fa, da, 0); ha_ = ha[A_] - np.where(~fa, db, 0)
            koB = fa & (hb_ <= 0); koA = (~fa) & (ha_ <= 0)
            hb_ = np.where(~fa & ~koA, hb_ - da, hb_); ha_ = np.where(fa & ~koB, ha_ - db, ha_)
            koB = koB | (hb_ <= 0); koA = koA | (ha_ <= 0)
            hb[A_] = hb_; ha[A_] = ha_
            win[A_[koB]] = 1; win[A_[koA & ~koB]] = 0
            alive = A_[~(koA | koB)]
        win[alive] = 0.5
        res[s] = win.reshape(m, nb).mean(1)
    return res
