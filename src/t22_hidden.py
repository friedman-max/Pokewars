"""t22: hidden 5-class cyclic factor ("RPSLS"). Each species has a hidden class h in 0..4; species with (h_b-h_a)%5 in {1,2}
gets a ~1.6x damage multiplier vs the opponent (and 1/1.6 the other way). Labels are fitted from LABELED train rows only
(excluding val split seed 0 unless --full) by coordinate ascent of a stats/types duel-sim accuracy, initialised from the
SVD of a learned matrix (plane of singular values 3-4). Output: out/t22/hidden5[_full].npy (class index order).
python -I src/t22_hidden.py [--full 1] [--M out/t21/nh_mix_M.npy]"""
import sys, os, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t22_sim import *
ap = argparse.ArgumentParser(); ap.add_argument('--full', type=int, default=0); ap.add_argument('--M', default=os.path.join(ROOT, 'out', 't21', 'nh_mix_M.npy'))
ap.add_argument('--P', type=float, default=30); ap.add_argument('--h', type=float, default=1.6)
g = ap.parse_args()
Mm = np.load(g.M).astype(float) / 10
Z = np.log(np.clip(Mm, 1e-3, 1 - 1e-3) / np.clip(1 - Mm, 1e-3, 1))
U, s, Vt = np.linalg.svd(Z)
c = np.exp(1j * np.arctan2(U[:, 3], U[:, 2]))
cent = np.exp(1j * (np.linspace(-np.pi, np.pi, 5, endpoint=False) + 0.3))
for it in range(50):
    lab = np.argmin(np.abs(c[:, None] - cent[None]), 1); cent = np.array([c[lab == k].mean() for k in range(5)]); cent /= np.abs(cent)
o = np.argsort(np.angle(cent)); rank = np.empty(5, int); rank[o] = np.arange(5); L5 = rank[lab]
a, b, y = labeled()
np.random.seed(0); idx = np.random.permutation(len(a)); tr = idx if g.full else idx[15000:]
a, b, y = a[tr], b[tr], y[tr]
HP, (At, De, Sa, Sd, Sp) = stats(100, 31)
bp = np.zeros((N, 19, 2))
for i in range(N):
    bp[i, t1[i], :] = g.P
    if t2[i]: bp[i, t2[i], :] = g.P
da0 = dmg_matrix(bp, 100, 31, a, b, stab=1)[0]; db0 = dmg_matrix(bp, 100, 31, b, a, stab=1)[0]
def wins(d):
    hm = np.choose(d, [1, g.h, g.h, 1 / g.h, 1 / g.h]); da = da0 * hm; db = db0 / hm
    na = np.ceil(HP[b] / np.maximum(da, 1e-9)); nb = np.ceil(HP[a] / np.maximum(db, 1e-9))
    return np.where(na < nb, 1, np.where(na > nb, 0, np.where(Sp[a] > Sp[b], 1, np.where(Sp[a] == Sp[b], .5, 0))))
# the labels are only defined up to a cyclic rotation and the orientation; fix orientation so that d in {1,2} means a wins
def acc(L): w = wins((L[b] - L[a]) % 5); return np.mean(np.abs(w - y) < 0.5)
if acc((-L5) % 5) > acc(L5): L5 = (-L5) % 5
print('init acc', acc(L5), 'sizes', np.bincount(L5, minlength=5), flush=True)
for it in range(5):
    sc = np.zeros((N, 5))
    for cand in range(5):
        wa = wins((L5[b] - cand) % 5); wb = wins((cand - L5[a]) % 5)
        ga = 1 - np.abs(wa - y); gb = 1 - np.abs(wb - y)
        sc[:, cand] += np.bincount(a, ga, N) + np.bincount(b, gb, N)
    new = sc.argmax(1); ch = (new != L5).sum(); L5 = new
    marg = np.sort(sc, 1); print('iter', it, 'changed', ch, 'acc', acc(L5), 'sizes', np.bincount(L5, minlength=5), 'min margin', (marg[:, -1] - marg[:, -2]).min(), flush=True)
    if ch == 0: break
np.save(os.path.join(ROOT, 'out', 't22', 'hidden5%s.npy' % ('_full' if g.full else '')), L5)
