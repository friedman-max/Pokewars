"""t14: held diagnosis of the precise look-alike refit (out/tgpu/t14_prec) vs the tmpl12 template scores (analysis only: pseudo-truth).
  python -I t14_eval.py [--u0 0.75 --pmin 0.003]"""
import os, sys, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from t14_score import fd, prec_fd, vpen, META
from t14_sel import sel
from t13_erran import load
import tmpl12_cal as tc
NM = {}
for x in META: NM.setdefault(int(x['species_id']), x['identifier'])
nm = lambda c: NM.get(int(tc.C2D[c]), str(c))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--u0', type=float, default=0.75); ap.add_argument('--pmin', type=float, default=0.003); g = ap.parse_args()
    d = load(['tmpl12']); vpv = vpen('old'); Fd, _ = fd('held', vpv); PD = prec_fd('held', vpv)
    scope = np.zeros(len(d['tl']), bool); scope[list(Fd.keys())] = True
    C = sel(d['Ih'], d['Lh'], scope, 5, g.pmin, g.u0); tl, tcf = d['tl'], d['tc']
    G = collections.defaultdict(lambda: [0, 0, 0, [], []])   # n, old correct, prec correct, old margins, prec margins
    for i, cs in C.items():
        t = int(tl[i])
        if tcf[i] < 0.99 or t not in cs: continue
        c, s = Fd[i]; pos = {int(x): j for j, x in enumerate(c)}; cs = [x for x in cs if x in pos and (i, x) in PD]
        if t not in cs or len(cs) < 2: continue
        so = {x: s[pos[x]] for x in cs}; sp = {x: PD[(i, x)] for x in cs}
        oth = [x for x in cs if x != t]; key = ' / '.join(sorted([nm(x) for x in [t] + oth[:1]]))
        mo = so[t] - max(so[x] for x in oth); mp = sp[t] - max(sp[x] for x in oth)
        for k in (key, 'ALL'):
            G[k][0] += 1; G[k][1] += mo > 0; G[k][2] += mp > 0; G[k][3].append(mo); G[k][4].append(mp)
    print(f'{"group (truth vs best other in C)":40s}   n  old_acc prec_acc  med_margin old/prec')
    for k, (n, a, b, mo, mp) in sorted(G.items(), key=lambda kv: -kv[1][0]):
        if n >= 3 or k == 'ALL': print(f'{k:40s} {n:4d}   {a / n:.2f}    {b / n:.2f}     {np.median(mo):+6.1f} / {np.median(mp):+6.1f}')
    # analysis pairs: wrong held images, truth vs top1, old vs precise
    import pickle; A = pickle.load(open('../out/t14/sel_held.pkl', 'rb'))['A']
    imgs = sorted({i for i, _ in A}); fixed = 0; n = 0; gaps = []
    for i in imgs:
        t = int(tl[i]); p = int(d['Ih'][i, 0])
        if (i, t) not in PD or (i, p) not in PD or i not in Fd: continue
        c, s = Fd[i]; pos = {int(x): j for j, x in enumerate(c)}
        go = s[pos[p]] - s[pos[t]] if t in pos and p in pos else np.nan; gp = PD[(i, p)] - PD[(i, t)]
        n += 1; fixed += gp < 0; gaps.append((i, nm(t), nm(p), round(go, 1), round(gp, 1)))
    print(f'analysis (wrong held images, truth vs pooled top1): {n} imgs, precise truth > top1 in {fixed}')
    for x in sorted(gaps, key=lambda x: -(x[3] if x[3] == x[3] else 99)): print('  ', x)
