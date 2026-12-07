import numpy as np, pandas as pd, json
D = pd.read_pickle('../out/t31/labfits.pkl'); R = pd.read_pickle('../out/t24/labrows.pkl')
truth = R[R.y == 1].set_index('li').cls
D['t'] = truth.reindex(D.img.values).values
D = D[~np.isnan(D.t)]; D['y'] = (D.cls == D.t).astype(int)
best = D.loc[D.groupby(['img', 'cls']).s.idxmax()]          # best variant per pair
tb = best[best.y == 1]
nv = 16854
print('truth images', len(tb), 'distinct truth variants', tb.v.nunique())
rng = np.random.default_rng(0); half = rng.random(20500) < 0.5
def evaluate(test_mask, wl, pen):
    # score per (img, cls) = max over rows; rows with non-whitelisted variants get -pen
    d = D[test_mask[D.img.values]].copy()
    d['s2'] = d.s - pen * (~wl[d.v.values])
    out = {}
    for col in ('s', 's2'):
        b = d.groupby(['img', 'cls'])[col].max().reset_index()
        b['y'] = (b.cls.values == truth.reindex(b.img.values).values).astype(int)
        top = b.loc[b.groupby('img')[col].idxmax()]
        out[col] = top.y.mean()
    return out, test_mask.sum()
for k in (1, 2):
    for pen in (2, 5, 10, 1e9):
        res = []
        for tr in (half, ~half):
            cnt = np.bincount(tb[tr[tb.img.values]].v.values, minlength=nv)
            wl = cnt >= k
            # classes with no whitelisted variant at all: whitelist everything for them
            vcls = np.zeros(nv, np.int64)
            res.append(evaluate(~tr, wl, pen)[0])
        print(f'k {k} pen {pen}: base %.4f / %.4f  wl %.4f / %.4f' % (res[0]['s'], res[1]['s'], res[0]['s2'], res[1]['s2']), flush=True)
