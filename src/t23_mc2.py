"""t23: Monte Carlo battle with per-battle random IVs (0-31) and integer Gen-V damage formula.
Options in pr: P (own-type power), Pb (typeless backup power), stab, h (hidden mult), q (miss), c/m (crit), L,
ivr (IV range max, 31), ev, sel ('best' by expected damage under drawn stats), hmode ('sym' a*h,b/h | 'mul' a*h only)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
D0 = dict(P=30., Pb=20., stab=1.5, h=1.6, q=0.0, c=1 / 24, m=1.5, L=100, ivr=31, ev=0, hmode='sym', tmax=400, floor=1, rmin=85, spdiv=0, nat=0, evr=0, lmin=0)

def eff_tab(x, z):
    out = []
    for k in (t1[x], t2[x]):
        e = E[k, t1[z]] * np.where(t2[z] > 0, E[k, t2[z]], 1.0)
        out.append(np.where(k > 0, e, -1.0))
    return np.array(out).T  # [n,2]

def mc2(a, b, pr, nb=1024, seed=0, chunk=1000):
    pr = {**D0, **pr}; rng = np.random.default_rng(seed); L = pr['L']; lv = np.floor(2 * L / 5 + 2)
    d = (HID[b] - HID[a]) % 5; hm = np.choose(d, [1, pr['h'], pr['h'], 1 / pr['h'], 1 / pr['h']])
    ea_all = eff_tab(a, b); eb_all = eff_tab(b, a)
    res = np.zeros(len(a)); dr = np.zeros(len(a))
    for i0 in range(0, len(a), chunk):
        s = slice(i0, i0 + chunk); m = len(a[s]); n = m * nb
        A = np.repeat(a[s], nb); B = np.repeat(b[s], nb)
        def draw(X):
            iv = rng.integers(0, pr['ivr'] + 1, (len(X), 6))
            ev = rng.integers(0, pr['evr'] + 1, (len(X), 6)) if pr['evr'] else pr['ev']
            Lx = rng.integers(pr['lmin'], L + 1, len(X))[:, None] if pr['lmin'] else L
            st = np.floor((2 * S[X] + iv + ev // 4) * Lx / 100) + 5
            if pr['nat']:
                up = rng.integers(1, 6, len(X)); dn = rng.integers(1, 6, len(X)); ar = np.arange(len(X))
                nm = np.ones((len(X), 6)); nm[ar, up] *= 1.1; nm[ar, dn] /= 1.1; nm[ar, dn] = np.where(up == dn, 1.0, 0.9)
                st = np.floor(st * nm)
            st[:, 0] = st[:, 0] - 5 + Lx + 10 if np.ndim(Lx) == 0 else st[:, 0] - 5 + Lx[:, 0] + 10
            return st, (Lx[:, 0] if np.ndim(Lx) else np.full(len(X), L))
        (sa, la) = draw(A); (sb, lb) = draw(B)
        ea = np.repeat(ea_all[s], nb, 0); eb = np.repeat(eb_all[s], nb, 0); h = np.repeat(hm[s], nb)
        def options(sx, sz, e, hmul, lv):
            """pre-roll integer base damage for: type1 phys, type1 spec, type2 phys, type2 spec, backup phys, backup spec;
            returns chosen (base before roll, multiplier after roll)."""
            best = np.zeros(len(sx)); bmul = np.zeros(len(sx)); bbase = np.zeros(len(sx))
            for j in range(2):
                for (ai, di) in ((1, 2), (3, 4)):
                    base = np.floor(np.floor(lv * pr['P'] * sx[:, ai] / sz[:, di]) / 50) + 2 if pr['floor'] else lv * pr['P'] * sx[:, ai] / sz[:, di] / 50 + 2
                    mul = pr['stab'] * e[:, j] * hmul
                    exp_ = np.where(e[:, j] >= 0, base * mul, -1)
                    u = exp_ > best; best = np.where(u, exp_, best); bmul = np.where(u, mul, bmul); bbase = np.where(u, base, bbase)
            for (ai, di) in ((1, 2), (3, 4)):
                base = np.floor(np.floor(lv * pr['Pb'] * sx[:, ai] / sz[:, di]) / 50) + 2 if pr['floor'] else lv * pr['Pb'] * sx[:, ai] / sz[:, di] / 50 + 2
                mul = hmul; exp_ = base * mul
                u = exp_ > best; best = np.where(u, exp_, best); bmul = np.where(u, mul, bmul); bbase = np.where(u, base, bbase)
            return bbase, bmul
        hma = h if pr['hmode'] == 'sym' else np.maximum(h, 1); hmb = 1 / h if pr['hmode'] == 'sym' else np.maximum(1 / h, 1)
        basea, mula = options(sa, sb, ea, hma, np.floor(2 * la / 5 + 2)); baseb, mulb = options(sb, sa, eb, hmb, np.floor(2 * lb / 5 + 2))
        hpa = sa[:, 0].copy(); hpb = sb[:, 0].copy()
        spa = sa[:, 5]; spb = sb[:, 5]
        af = np.where(spa > spb, True, np.where(spa < spb, False, rng.random(n) < 0.5))
        win = np.full(n, -1.0); alive = np.arange(n)
        def hit(base, mul):
            r = rng.integers(pr['rmin'], 101, len(base))
            dm = np.floor(base * r / 100) if pr['floor'] else base * r / 100
            cr = rng.random(len(base)) < pr['c']
            dm = np.where(cr, np.floor(dm * pr['m']) if pr['floor'] else dm * pr['m'], dm)
            dm = np.floor(dm * mul) if pr['floor'] else dm * mul
            dm = np.where(mul > 0, np.maximum(dm, 1), 0)
            return dm * (rng.random(len(base)) >= pr['q'])
        for t in range(int(pr['tmax'])):
            if len(alive) == 0: break
            I = alive; fa = af[I]
            da = hit(basea[I], mula[I]); db = hit(baseb[I], mulb[I])
            hb_ = hpb[I] - np.where(fa, da, 0); ha_ = hpa[I] - np.where(~fa, db, 0)
            koB = fa & (hb_ <= 0); koA = (~fa) & (ha_ <= 0)
            hb_ = np.where(~fa & ~koA, hb_ - da, hb_); ha_ = np.where(fa & ~koB, ha_ - db, ha_)
            koB = koB | (hb_ <= 0); koA = koA | (ha_ <= 0)
            hpb[I] = hb_; hpa[I] = ha_
            win[I[koB]] = 1; win[I[koA & ~koB]] = 0
            alive = I[~(koA | koB)]
        win[alive] = 0.5
        res[s] = win.reshape(m, nb).mean(1)
    return res
