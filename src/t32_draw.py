"""t32: draw analysis (odd 2048-counts)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
a, b, y = labeled()
c = np.round(y * 2048).astype(int); print('non-integer', np.abs(y*2048-c).max())
odd = c % 2 == 1
sim = np.load(os.path.join(ROOT, 'out/t23/tf_nsF_lab.npy'))
print('odd frac', odd.mean())
# odd vs y bins
for lo, hi in [(0,.001),(.001,.05),(.05,.2),(.2,.4),(.4,.6),(.6,.8),(.8,.95),(.95,.999),(.999,1.01)]:
    m = (y>=lo)&(y<hi); print('y[%.3f,%.3f) n %d odd %.3f' % (lo,hi,m.sum(), odd[m].mean() if m.sum() else -1))
HP, (At, De, Sa, Sd, Sp) = stats()
# immunity / type features
def beste(x, z):
    e1 = eff(t1[x], z); e2 = np.where(t2[x] > 0, eff(t2[x], z), 0); return np.maximum(e1, e2)
ea, eb = beste(a, b), beste(b, a)
mid = (y > .05) & (y < .95)
for nm, f in [('ea0', ea == 0), ('eb0', eb == 0), ('either0', (ea == 0) | (eb == 0)), ('d0', (HID[b]-HID[a])%5==0),
              ('sameSp', Sp[a]==Sp[b]), ('lowatk', (np.maximum(At,Sa)[a]<150)&(np.maximum(At,Sa)[b]<150)), ('highHP', (HP[a]>350)&(HP[b]>350)),
              ('highdef', (np.maximum(De,Sd)[a]>300)&(np.maximum(De,Sd)[b]>300))]:
    for mm, nmm in [(mid, 'mid'), (~mid, 'ext')]:
        s = f & mm; print('%-8s %s n %6d odd %.3f | not: %.3f' % (nm, nmm, s.sum(), odd[s].mean() if s.sum() else -1, odd[~f & mm].mean()))
# draw rate estimate: P(odd) = (1-exp(-2 lam))/2
po = odd[mid].mean(); print('mid lam', -np.log(1-2*po)/2)
# expected odd under 'draw rate depends on battle length': use sim turns proxy
