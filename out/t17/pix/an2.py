import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
def feats(z, pool=2):
    Z = z['Z']; OK = z['OK']; n = len(Z); g = 48 // pool
    Zp = (Z * 1).reshape(n, g, pool, g, pool).mean((2, 4)).reshape(n, -1); return Zp
for f in sys.argv[1:]:
    z = np.load(f); y = z['y']
    for pool in (2, 4):
        A = feats(z, pool); cv = StratifiedKFold(5, shuffle=True, random_state=0)
        for nm in ('lda', 'lr1e-3', 'lr1e-2'):
            P = np.zeros(len(y))
            for tr, te in cv.split(A, y):
                if nm == 'lda':
                    m0, m1 = A[tr][y[tr] == 0].mean(0), A[tr][y[tr] == 1].mean(0); v = A[tr].var(0) + 0.02
                    s = (((A[te] - m0) ** 2 - (A[te] - m1) ** 2) / (2 * v)).sum(1)
                    # calibrate scale on train via 1-d logistic
                    st = (((A[tr] - m0) ** 2 - (A[tr] - m1) ** 2) / (2 * v)).sum(1)
                    lr = LogisticRegression(C=1.0).fit(st[:, None], y[tr]); P[te] = lr.predict_proba(s[:, None])[:, 1]
                else:
                    mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-3
                    lr = LogisticRegression(C=float(nm[2:]), max_iter=3000).fit((A[tr] - mu) / sd, y[tr]); P[te] = lr.predict_proba((A[te] - mu) / sd)[:, 1]
            P = np.clip(P, 1e-4, 1 - 1e-4); ll = -np.mean(y * np.log(P) + (1 - y) * np.log(1 - P))
            print(f, 'pool', pool, nm, 'acc %.3f logloss %.3f' % (((P > .5) == y).mean(), ll))
