"""t22: moveset duel simulator (PokeAPI movesets). Library + eval (python -I src/t22_sim.py eval).
Species index = class index i (0..1024), dex = c2d[i] (as in feat.species_table / hyb3)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from feat import species_table, E, ROOT
MD = os.path.join(ROOT, 'data', 'pokeapi_moves') + os.sep
dex, S, t1, t2, hw = species_table(); N = 1025
mv = pd.read_csv(MD + 'moves.csv').set_index('id')
meta = pd.read_csv(MD + 'move_meta.csv').set_index('move_id')
pm = pd.read_csv(MD + 'pokemon_moves.csv')
pm = pm[pm.pokemon_id <= 1025]
vg = pd.read_csv(MD + 'version_groups.csv').set_index('id')
pab = pd.read_csv(MD + 'pokemon_abilities.csv'); ab = pd.read_csv(MD + 'abilities.csv').set_index('id')
d2c = {d: i for i, d in enumerate(dex)}
# move attributes
mv = mv[mv.id.isin(pm.move_id) if 'id' in mv.columns else mv.index.isin(pm.move_id)]
MAIN = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 20, 23, 25]  # main-series VGs (by order)
ORD = vg.loc[MAIN, 'order'].to_dict()
BAD = {'self-destruct', 'explosion', 'memento', 'final-gambit', 'misty-explosion', 'focus-punch', 'dream-eater',
       'last-resort', 'belch', 'snore', 'synchronoise', 'steel-beam', 'mind-blown', 'shell-trap', 'sky-drop', 'future-sight',
       'doom-desire', 'fake-out', 'first-impression', 'natural-gift', 'spit-up', 'struggle', 'self-destruct', 'burn-up',
       'double-shock', 'hyperspace-fury', 'dark-void', 'counter', 'mirror-coat', 'metal-burst'}
CHARGE = {'solar-beam', 'solar-blade', 'sky-attack', 'razor-wind', 'skull-bash', 'dig', 'fly', 'dive', 'bounce',
          'phantom-force', 'shadow-force', 'freeze-shock', 'ice-burn', 'geomancy', 'meteor-beam', 'electro-shot'}
RECHARGE = {'hyper-beam', 'giga-impact', 'blast-burn', 'hydro-cannon', 'frenzy-plant', 'rock-wrecker', 'roar-of-time',
            'prismatic-laser', 'eternabeam', 'meteor-assault'}


def move_table(opts):
    m = mv.copy()
    m['acc'] = m.accuracy.fillna(100) / 100
    mm = meta.reindex(m.index)
    mn, mx = mm.min_hits.values, mm.max_hits.values
    hits = np.where(np.isnan(mx), 1, np.where((mn == 2) & (mx == 5), 3.1, (np.nan_to_num(mn) + np.nan_to_num(mx)) / 2))
    m['hits'] = np.maximum(hits, 1)
    m['drain'] = mm.drain.fillna(0).values
    m['crit'] = mm.crit_rate.fillna(0).values
    p = m.power.copy()
    if opts.get('fixed', 1):  # level-dependent fixed damage moves treated as "power" later
        pass
    eff = p * m.acc * m.hits
    if opts.get('charge', 1):
        eff[m.identifier.isin(CHARGE)] *= 0.5; eff[m.identifier.isin(RECHARGE)] *= 0.5
    if opts.get('bad', 1):
        eff[m.identifier.isin(BAD)] = np.nan
    if opts.get('noacc', 0): eff = p * m.hits
    m['eff'] = eff
    return m


def pools(var):
    """var: (vgmode, methods, lastk, maxlev). Returns dict dex -> array of move ids."""
    vgmode, methods, lastk, maxlev = var
    q = pm[pm.pokemon_move_method_id.isin(methods)]
    out = {}
    g = q.groupby('pokemon_id')
    for d, r in g:
        if vgmode == 'latest':
            vgs = [v for v in r.version_group_id.unique() if v in ORD]
            if not vgs: vgs = list(r.version_group_id.unique())
            best = max(vgs, key=lambda v: ORD.get(v, 0)); r = r[r.version_group_id == best]
        elif vgmode == 'all':
            pass
        else:  # specific vg id; fall back to latest
            if (r.version_group_id == vgmode).any(): r = r[r.version_group_id == vgmode]
            else:
                vgs = [v for v in r.version_group_id.unique() if v in ORD] or list(r.version_group_id.unique())
                r = r[r.version_group_id == max(vgs, key=lambda v: ORD.get(v, 0))]
        if maxlev is not None:
            r = r[(r.pokemon_move_method_id != 1) | (r.level <= maxlev)]
        if lastk:
            r = r.sort_values(['level', 'order']).drop_duplicates('move_id', keep='last')
            r = r.iloc[-lastk:]
        out[d] = r.move_id.unique()
    return out


def bp_table(P, m, L=100):
    """best effective power per (species, type 1..18, class 2/3) incl. nothing else. shape N x 19 x 2"""
    bp = np.zeros((N, 19, 2)); pri = np.zeros((N, 19, 2))
    T = m.type_id.to_dict(); C = m.damage_class_id.to_dict(); Ef = m.eff.to_dict(); Pr = m.priority.to_dict()
    for i in range(N):
        for mid in P.get(dex[i], []):
            e = Ef.get(mid, np.nan)
            if not (e > 0) or C[mid] == 1: continue
            k = T[mid]; c = C[mid] - 2
            if e > bp[i, k, c]: bp[i, k, c] = e; pri[i, k, c] = Pr[mid]
    return bp, pri


def stats(L=100, iv=31):
    HP = np.floor((2 * S[:, 0] + iv) * L / 100) + L + 10
    o = [np.floor((2 * S[:, k] + iv) * L / 100) + 5 for k in range(1, 6)]
    return HP, o


def dmg_matrix(bp, L=100, iv=31, rows=None, cols=None, stab=1.5, rnd=0.925, crit=1 / 24):
    """expected damage per turn of best move, attacker rows vs defender cols (index arrays, paired)."""
    HP, (At, De, Sa, Sd, Sp) = stats(L, iv)
    x, z = rows, cols
    best = np.zeros(len(x)); bk = np.zeros(len(x), int); bc = np.zeros(len(x), int); beff = np.zeros(len(x))
    lv = 2 * L / 5 + 2
    for k in range(1, 19):
        e = E[k, t1[z]] * np.where(t2[z] > 0, E[k, t2[z]], 1)
        st = np.where((t1[x] == k) | (t2[x] == k), stab, 1.0)
        for c, (A, D) in enumerate(((At, De), (Sa, Sd))):
            p = bp[x, k, c]
            d = (lv * p * A[x] / D[z] / 50 + 2) * st * e * rnd * (1 + 0.5 * crit) * (p > 0)
            u = d > best; best = np.where(u, d, best); bk = np.where(u, k, bk); bc = np.where(u, c, bc); beff = np.where(u, e, beff)
    return best, bk, bc, beff


def duel(bp, a, b, L=100, iv=31, **kw):
    HP, (At, De, Sa, Sd, Sp) = stats(L, iv)
    da, ka, ca, ea = dmg_matrix(bp, L, iv, a, b, **kw); db, kb, cb, eb = dmg_matrix(bp, L, iv, b, a, **kw)
    na = np.ceil(HP[b] / np.maximum(da, 1e-9)); nb = np.ceil(HP[a] / np.maximum(db, 1e-9))
    fa = Sp[a] > Sp[b]; tie = Sp[a] == Sp[b]
    win = np.where(na < nb, 1, np.where(na > nb, 0, np.where(fa, 1, np.where(tie, .5, 0))))
    return win, na, nb, da / HP[b], db / HP[a], ea, eb


def labeled():
    tr = pd.read_csv(os.path.join(ROOT, 'data', 'train.csv')).dropna(subset=['pokemon_id1'])
    return tr.pokemon_id1.values.astype(int) - 1, tr.pokemon_id2.values.astype(int) - 1, tr.result.values / 10


def score(win, na, nb, fa, y):
    m = y != 0.5
    acc = np.mean((y[m] > 0.5) == (win[m] > 0.5))
    rm = np.sqrt(np.mean((win - y) ** 2)) * 10
    return acc, rm


if __name__ == '__main__' and sys.argv[1:] == ['eval']:
    a, b, y = labeled()
    HP, (At, De, Sa, Sd, Sp) = stats()
    for var in [('latest', [1], 0, None), ('latest', [1], 4, 100), ('latest', [1], 4, 50), ('latest', [1, 2, 3, 4], 0, None),
                ('latest', [1, 4], 0, None), ('all', [1], 0, None), ('all', [1, 2, 3, 4], 0, None), (25, [1], 0, None),
                (20, [1], 0, None), (18, [1], 0, None)]:
        P = pools(var)
        for o in [dict()]:
            m = move_table(o); bp, pri = bp_table(P, m)
            for L in (100, 50):
                win, na, nb, *_ = duel(bp, a, b, L)
                acc, rm = score(win, na, nb, Sp[a] > Sp[b], y)
                print(var, o, 'L', L, 'acc %.4f rmse %.3f' % (acc, rm), 'empty', int((bp.max((1, 2)) == 0).sum()), flush=True)


def sum_table(P, m, status0=True):
    """sum of effective power and count per (species,type,class); total count (incl. status moves if status0)."""
    sp = np.zeros((N, 19, 2)); cnt = np.zeros((N, 19, 2)); tot = np.zeros(N)
    T = m.type_id.to_dict(); C = m.damage_class_id.to_dict(); Ef = m.eff.to_dict()
    for i in range(N):
        for mid in P.get(dex[i], []):
            if mid not in C: continue
            e = Ef.get(mid, np.nan)
            if C[mid] == 1 or not (e > 0):
                tot[i] += status0; continue
            k = T[mid]; c = C[mid] - 2; sp[i, k, c] += e; cnt[i, k, c] += 1; tot[i] += 1
    return sp, cnt, np.maximum(tot, 1)


def mean_dmg(sp, cnt, tot, x, z, L=100, iv=31, stab=1.5, rnd=0.925, crit=1 / 24):
    HP, (At, De, Sa, Sd, Sp) = stats(L, iv); lv = 2 * L / 5 + 2; s = np.zeros(len(x))
    for k in range(1, 19):
        e = E[k, t1[z]] * np.where(t2[z] > 0, E[k, t2[z]], 1)
        st = np.where((t1[x] == k) | (t2[x] == k), stab, 1.0)
        for c, (A, D) in enumerate(((At, De), (Sa, Sd))):
            s += (lv * sp[x, k, c] * A[x] / D[z] / 50 + 2 * cnt[x, k, c]) * st * e
    return s / tot[x] * rnd * (1 + 0.5 * crit)


def duel_mean(T_, a, b, L=100, iv=31):
    HP, (At, De, Sa, Sd, Sp) = stats(L, iv)
    da = mean_dmg(*T_, a, b, L, iv); db = mean_dmg(*T_, b, a, L, iv)
    na = np.ceil(HP[b] / np.maximum(da, 1e-9)); nb = np.ceil(HP[a] / np.maximum(db, 1e-9))
    fa = Sp[a] > Sp[b]; tie = Sp[a] == Sp[b]
    win = np.where(na < nb, 1, np.where(na > nb, 0, np.where(fa, 1, np.where(tie, .5, 0))))
    return win, na, nb, da / HP[b], db / HP[a]


if __name__ == '__main__' and sys.argv[1:] == ['eval2']:
    a, b, y = labeled()
    for var in [('latest', [1], 0, None), ('latest', [1], 4, 100), ('latest', [1, 2, 3, 4], 0, None), ('all', [1], 0, None), ('all', [1, 2, 3, 4], 0, None)]:
        P = pools(var); m = move_table({})
        for s0 in (True, False):
            T_ = sum_table(P, m, s0)
            win, na, nb, ra, rb = duel_mean(T_, a, b)
            acc, rm = score(win, na, nb, None, y)
            # continuous: ratio of damage fractions
            q = np.log(ra / np.maximum(rb, 1e-9)); r = np.corrcoef(q[np.isfinite(q)], y[np.isfinite(q)])[0, 1]
            print(var, 'status0', s0, 'acc %.4f rmse %.3f corr(logratio,y) %.3f' % (acc, rm, r), flush=True)
