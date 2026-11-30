"""t24: learned candidate-verification net (an extra re-ranker feature next to the hand-built corruption likelihood).
Input per (image, candidate class) = the candidate's template best fit (a2 renderer, t24_lib.render = t17_resid.render): 3 channels
  z = (x - bg) / (fg - bg) (LS fg/bg on valid pixels, clipped -1.5..2.5, 0.5 at S&P pixels), m = rendered mask, valid.
Net (t24_lib.Net): small CNN -> one logit, trained listwise (softmax over each image's candidates, truth = target) on labeled
train images fitted to truth + 11 hard negatives (src/t24_data.py; Kaggle job vlab:lab:a2:R16:N6:P4, out/t24/pipe_lab.sh).
Training + held / test scoring run on Kaggle GPU (kaggle/vnet24, out/t24/pipe_vnet.sh).
  python -I t24_vnet.py lab --job out/t24/k/vlab_lab_a2_R16_N6_P4.npz  -> out/t24/labrows.pkl (best row per pair, template score s)
  python -I t24_vnet.py pack                                          -> kaggle/vnet24_ds/ (labrows, held/test rows + images)
  python -I t24_vnet.py report --tag v1                               (lab val: template vs net vs combination; held pseudo-truth check)
  python -I t24_vnet.py imp --dir out/t24/kv --tag v1                 -> out/t24/vnet_v1_{held,test}.pkl (img, cls, vl)"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from pipeline import P

OUT = P('out', 't24'); os.makedirs(OUT, exist_ok=True)
POSE = ['ang', 'scale', 'tx', 'ty', 'shear', 'aniso', 'blur', 'sig']


def tscore(z):
    """template score of a fit row (same as t17_resid.best_rows / t15.fits)."""
    import t14_score as ts, tmpl7_eval as t7
    return z['ll'] + 1.2 * z['erase'] - ts.vpen('old')[z['S'][:, 0].astype(np.int64)] - t7.penfun(z, t7.parse_pen('as_=200'))


def lab_rows(job):
    from t24_lib import metrics
    z = np.load(job); z = {k: z[k] for k in z.files}; s = tscore(z); sel = np.load(P('out', 't24', 'lab_sel.npz'))
    key = z['img'].astype(np.int64) * 2000 + z['cls']; od = np.lexsort((-s, key)); f = od[np.r_[True, key[od][1:] != key[od][:-1]]]
    R = pd.DataFrame(dict(li=z['img'][f].astype(np.int64), cls=z['cls'][f].astype(np.int64), v=z['S'][f, 0].astype(np.int64), flip=z['S'][f, 1],
                          s=s[f], **{k: z[k][f] for k in POSE}))
    R['y'] = (R.cls.values == sel['c'][R.li.values]).astype(np.int8); R['low'] = sel['low'][R.li.values]
    R.to_pickle(P('out', 't24', 'labrows.pkl')); print('labrows', len(R), 'images', R.li.nunique(), 'truth rows', int(R.y.sum()), 'fit sec', float(z['sec']))
    print('template top-1 within candidates:', metrics(R.s.values, R.li.values, R.y.values))
    lo = R.low.values == 1; print('  low-snr images:', metrics(R.s.values[lo], R.li.values[lo], R.y.values[lo]))


def split_rows(split):
    from t17_resid import best_rows
    f = P('out', 't24', f'rows_{split}.pkl')
    if os.path.exists(f): return pd.read_pickle(f)
    B = best_rows(split); B.to_pickle(f); return B


def split_X(split, imgs):
    from tmpl_lib import images
    if split == 'held': names = np.load(P('out', 't13', 'cache_tmpl14.npz'), allow_pickle=True)['hn']
    else: names = pd.read_csv(P('probs', 'tmpl14_test_names.csv')).iloc[:, 0].values
    return images(names[imgs], 'train' if split == 'held' else 'test')


def pack(g):
    od = P('kaggle', 'vnet24_ds'); os.makedirs(od, exist_ok=True)
    if os.path.exists(P('out', 't24', 'labrows.pkl')):
        R = pd.read_pickle(P('out', 't24', 'labrows.pkl'))
        np.savez_compressed(os.path.join(od, 'labrows.npz'), **{k: R[k].values for k in R.columns}); print('labrows', len(R))
    for split in ('held', 'test'):
        if os.path.exists(os.path.join(od, f'{split}_rows.npz')): continue
        B = split_rows(split); ui = np.unique(B.img.values); X = split_X(split, ui)
        cols = ['img', 'cls', 'v', 'flip'] + POSE
        np.savez_compressed(os.path.join(od, f'{split}_rows.npz'), ui=ui, X=X, **{k: B[k].values for k in cols})
        print(split, 'rows', len(B), 'images', len(ui), flush=True)
    import json
    json.dump({'title': 'pokewars-t24-vnet', 'id': 'friedmanmaxcornell/pokewars-t24-vnet', 'licenses': [{'name': 'CC0-1.0'}]},
              open(os.path.join(od, 'dataset-metadata.json'), 'w'))


def report(g):
    """lab val: template vs net vs combination; hard images = template margin < 5 nats or template wrong."""
    from scipy.optimize import minimize
    z = np.load(os.path.join(g.dir, f'val_{g.tag}.npz')); Rv = pd.DataFrame({k: z[k] for k in z.files})
    Rv = Rv[Rv.groupby('li').y.transform('sum') == 1].copy(); Rv['s0'] = Rv.s - Rv.groupby('li').s.transform('max')
    gi = Rv.li.values; u, inv = np.unique(gi, return_inverse=True); yy = Rv.y.values == 1

    def nll(w, cols):
        sc = sum(wi * Rv[c].values for wi, c in zip(w, cols)); mx = np.full(len(u), -1e9); np.maximum.at(mx, inv, sc)
        se = np.zeros(len(u)); np.add.at(se, inv, np.exp(sc - mx[inv])); return (np.log(se) + mx - np.bincount(inv, sc * yy, len(u))).mean()
    srt = Rv.sort_values(['li', 's'], ascending=[True, False]); m2 = srt.groupby('li').s.apply(lambda a: a.iloc[0] - a.iloc[1])
    tw = Rv.loc[Rv.groupby('li').s.idxmax()].set_index('li').y == 0; hard = (m2 < 5) | tw.reindex(m2.index); lo = Rv.groupby('li').low.first()
    # pairwise: truth vs the template's best negative
    neg = Rv[Rv.y == 0].sort_values('s', ascending=False).groupby('li').head(1).set_index('li'); tru = Rv[Rv.y == 1].set_index('li')
    pw = (tru.vl > neg.reindex(tru.index).vl); pws = (tru.s > neg.reindex(tru.index).s)
    print(f'val images {len(u)}; truth vs template-best negative: net wins {pw.mean():.4f} (hard {pw[hard].mean():.4f}), template wins {pws.mean():.4f} (hard {pws[hard].mean():.4f})')
    for cols in (['s0'], ['vl'], ['s0', 'vl']):
        r = minimize(nll, np.ones(len(cols)) * 0.5, args=(cols,), method='Nelder-Mead'); w = r.x
        Rv['c'] = sum(wi * Rv[c].values for wi, c in zip(w, cols)); top = Rv.loc[Rv.groupby('li').c.idxmax()].set_index('li').y
        print(f'{"+".join(cols):6s} w {np.round(w, 3)} nll {r.fun:.4f} top1 all {top.mean():.4f} hard {top[hard].mean():.4f} (n {int(hard.sum())}) '
              f'low-snr {top[lo == 1].mean():.4f} template-wrong {top[tw].mean():.4f} (n {int(tw.sum())})', flush=True)
    if os.path.exists(P('out', 't24', f'vnet_{g.tag}_held.pkl')): held_check(g.tag)


def held_check(tag):
    """held images (pseudo conf > 0.99) in template scope: truth vs tmpl20 top-K candidates by net logit / template score."""
    from t13_erran import load
    import t15_rerank as t15
    d = load(['tmpl12']); V = pd.read_pickle(P('out', 't24', f'vnet_{tag}_held.pkl')).set_index(['img', 'cls'])
    I = np.load(P('probs', 'tmpl20_unl_top32.npz'))['idx'].astype(np.int64)
    S = pd.read_pickle(P('out', 't24', 'rows_held.pkl'))
    ok = d['tc'] > 0.99; imgs = np.unique(S.img.values); imgs = imgs[ok[imgs]]
    for K in (2, 5, 12):
        rows = pd.DataFrame(dict(img=np.repeat(imgs, K), cls=I[imgs, :K].reshape(-1), r=np.tile(np.arange(K), len(imgs))))
        rows['vl'] = V.reindex(pd.MultiIndex.from_arrays([rows.img.values, rows.cls.values])).vl.values
        rows['y'] = rows.cls.values == d['tl'][rows.img.values]
        q = rows[rows.groupby('img').y.transform('sum') == 1].dropna(); q = q[q.groupby('img').vl.transform('size') == K]
        top = q.loc[q.groupby('img').vl.idxmax()]; t20 = q[q.r == 0]
        wr = t20.y.values == 0; fixed = top.set_index('img').y.reindex(t20.img[wr].values)
        print(f'held K{K}: images {q.img.nunique()} net top1 {top.y.mean():.4f} tmpl20 top1 {t20.y.mean():.4f}; on tmpl20-wrong ({int(wr.sum())}) net right {int(fixed.sum())}')


def imp(g):
    for split in ('held', 'test'):
        z = np.load(os.path.join(g.dir, f'vnet_{g.tag}_{split}.npz'))
        pd.DataFrame(dict(img=z['img'], cls=z['cls'], vl=z['vl'])).to_pickle(P('out', 't24', f'vnet_{g.tag}_{split}.pkl')); print(split, len(z['img']))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['lab', 'pack', 'report', 'imp', 'held'])
    ap.add_argument('--job'); ap.add_argument('--tag', default='v1'); ap.add_argument('--dir', default=P('out', 't24', 'kv'))
    g = ap.parse_args(); print(vars(g), flush=True)
    {'lab': lambda: lab_rows(g.job), 'pack': lambda: pack(g), 'report': lambda: report(g), 'imp': lambda: imp(g), 'held': lambda: held_check(g.tag)}[g.mode]()
