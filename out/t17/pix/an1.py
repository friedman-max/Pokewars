import sys, numpy as np
from scipy import ndimage as nd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import cross_val_score, StratifiedKFold
for f in sys.argv[1:]:
    z = np.load(f); y = z['y']; Z, Rr, OK, Mu = z['Z'], z['R'], z['OK'], z['MUc']
    inn = nd.binary_erosion(Mu.mean(0) > 0.97, iterations=3) & (OK.mean(0) > 0.9)
    out = nd.binary_erosion(Mu.mean(0) < 0.03, iterations=3) & (OK.mean(0) > 0.9)
    bnd = ~nd.binary_erosion(Mu.mean(0) > 0.5, iterations=2) & nd.binary_dilation(Mu.mean(0) > 0.5, iterations=2)
    print(f, 'n', len(y), 'pos', y.sum(), 'inner px', inn.sum(), 'outer px', out.sum(), 'bnd px', bnd.sum())
    # residual variance (noise units); note sampling at 48 from 32 correlates pixels but means are fine
    print('  mean R^2 inner %.3f outer %.3f bnd %.3f' % ((Rr[:, inn] ** 2).mean(), (Rr[:, out] ** 2).mean(), (Rr[:, bnd] ** 2).mean()))
    print('  mean R inner %.3f outer %.3f' % (Rr[:, inn].mean(), Rr[:, out].mean()))
    for c in (0, 1):
        m = Rr[y == c][:, inn].mean(0); se = Rr[y == c][:, inn].std(0) / np.sqrt((y == c).sum())
        print('  class', c, 'inner mean-resid map |t|>3 frac %.3f (chance ~0.003), max|t| %.1f' % ((np.abs(m / se) > 3).mean(), np.abs(m / se).max()))
    d = Rr[y == 0][:, inn].mean(0) - Rr[y == 1][:, inn].mean(0); se = np.sqrt(Rr[y == 0][:, inn].var(0) / (y == 0).sum() + Rr[y == 1][:, inn].var(0) / (y == 1).sum())
    print('  class diff map |t|>3 frac %.3f max|t| %.1f' % ((np.abs(d / se) > 3).mean(), np.abs(d / se).max()))
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    for nm, A in (('Z inner', Z[:, inn]), ('R inner', Rr[:, inn]), ('Z pooled4 inner', None), ('Z all', Z.reshape(len(y), -1)), ('pose', np.c_[z['p_scale'], z['p_aniso'], z['p_shear'], np.abs(z['p_ang']), z['p_blur'], z['p_fg'] - z['p_bg'], z['p_sig'], z['p_erase'], z['S'][:, 0] == z['S'][0, 0]])):
        if A is None:
            Zp = Z.reshape(len(y), 12, 4, 12, 4).mean((2, 4)); ip = inn.reshape(12, 4, 12, 4).all((1, 3)); A = Zp[:, ip]
        if A.shape[1] == 0: continue
        A = (A - A.mean(0)) / (A.std(0) + 1e-6)
        m = LogisticRegressionCV(Cs=[1e-4, 1e-3, 1e-2, 0.1, 1], cv=5, max_iter=2000)
        acc = cross_val_score(m, A, y, cv=cv, scoring='accuracy').mean(); ll = -cross_val_score(m, A, y, cv=cv, scoring='neg_log_loss').mean()
        print(f'  {nm:16s} feats {A.shape[1]:4d}  CV acc {acc:.3f}  logloss {ll:.3f} (ln2 0.693)')
