import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
for f, shared in (('lab_236_523.npz', {3848, 3849, 3850, 3852}), ('lab_589_924.npz', {4952, 4953, 4957})):
    z = np.load(f); v = z['S'][:, 0].astype(int); m = np.isin(v, list(shared)); y = z['y'][m]; n = m.sum()
    print(f, 'shared-mask images', n, 'class counts', np.bincount(y))
    for nm, A in (('Z pool2', z['Z'][m].reshape(n, 24, 2, 24, 2).mean((2, 4)).reshape(n, -1)), ('R pool2', z['R'][m].reshape(n, 24, 2, 24, 2).mean((2, 4)).reshape(n, -1)),
                  ('pose', np.c_[z['p_scale'], z['p_aniso'], z['p_shear'], np.abs(z['p_ang']), z['p_blur'], z['p_fg'] - z['p_bg'], z['p_bg'], z['p_sig'], z['p_erase'], z['p_eps']][m])):
        for C in (1e-3, 1e-2):
            P = np.zeros(n)
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(A, y):
                mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-3
                P[te] = LogisticRegression(C=C, max_iter=3000).fit((A[tr] - mu) / sd, y[tr]).predict_proba((A[te] - mu) / sd)[:, 1]
            P = np.clip(P, 1e-4, 1 - 1e-4); p0 = y.mean(); base = -(p0 * np.log(p0) + (1 - p0) * np.log(1 - p0))
            print(f'  {nm:8s} C{C}: acc {((P > .5) == y).mean():.3f} logloss {-np.mean(y*np.log(P)+(1-y)*np.log(1-P)):.3f} (prior {base:.3f})')
    Z = z['Z'][m].reshape(n, 24, 2, 24, 2).mean((2, 4)); d = Z[y == 0].mean(0) - Z[y == 1].mean(0); se = np.sqrt(Z[y == 0].var(0) / (y == 0).sum() + Z[y == 1].var(0) / (y == 1).sum())
    print('  diff-map |t|>4 px', int((np.abs(d / se) > 4).sum()), 'of 576, max |t| %.1f' % np.abs(d / se).max())
