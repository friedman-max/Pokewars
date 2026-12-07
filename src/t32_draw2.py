import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_sim import *
a, b, y = labeled()
c = np.round(y * 2048).astype(int); odd = c % 2 == 1
pr = {**DEF, 'raw': 1, 'cs': 40.4, 'ch': 141.6, 'c2': 1.6, 'P': 29., 'stab': 1.6, 'bk': 0.68, 'im': 0.0}
d = (HID[b] - HID[a]) % 5; hmul = np.choose(d, [1, 1.6, 1.6, 1/1.6, 1/1.6])
da, HP, Sp = base_dmg(a, b, pr); db, _, _ = base_dmg(b, a, pr)
da = da * hmul; db = db / hmul
ha = HP[b] / da; hb = HP[a] / db   # hits needed (mean X ~0.8 -> turns ~ h/0.8)
mid = (y > 0.02) & (y < 0.98)
L = np.minimum(ha, hb); R = np.abs(np.log(ha / hb))
print('mid rows', mid.sum())
for lo, hi in [(0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 9), (9, 14), (14, 25), (25, 1e9)]:
    m = mid & (L >= lo) & (L < hi); print('minhits [%g,%g) n %6d odd %.3f' % (lo, hi, m.sum(), odd[m].mean() if m.sum() else -1))
ls = np.abs(np.log(Sp[a] / Sp[b]))
for lo, hi in [(0, 1e-9), (1e-9, .02), (.02, .05), (.05, .1), (.1, .2), (.2, 1e9)]:
    m = mid & (ls >= lo) & (ls < hi); print('|log sp ratio| [%g,%g) n %6d odd %.3f' % (lo, hi, m.sum(), odd[m].mean() if m.sum() else -1))
