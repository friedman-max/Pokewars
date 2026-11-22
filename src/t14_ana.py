"""t14: look-alike analysis on the tmpl12 template fits (a2gx + a2gxd deep fits, 10-nat margin merge as tmpl12_cal m10).
  python -I t14_ana.py feat    -> out/t14/feat_<split>.npz: per (image, class) best template score + the chosen row's params
  python -I t14_ana.py ana     -> held error table: wrong images (pseudo-truth v3_top, analysis only), groups, IoU, truth rank,
                                 template gap, scale of true / predicted fits.
Score per row = ll + 1.2 erase - vpen[kind] - as_=200 shear pen (tmpl9 recipe); deep rows (src >= 3) count only beyond 10 nats."""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from pipeline import P

OUT = P('out', 't14'); os.makedirs(OUT, exist_ok=True)
VP = np.asarray([0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0], np.float32)
PK = ['scale', 'ang', 'aniso', 'blur', 'sig', 'shear', 'tx', 'ty', 'erase', 'll']


def feat(split, margin=10.0):
    vk = vkind9(); o = t7.parse_pen('as_=200'); R = {k: [] for k in ['ix', 'cls', 's', 'v', 'fl'] + PK}
    for f in sorted(glob.glob(P('out', 'tmpl12', 'a2gxd', f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase'] - VP[vk[z['S'][:, 0].astype(np.int64)]] - t7.penfun(z, o)
        deep = z['src'] >= 3; key = z['img'].astype(np.int64) * 2000 + z['cls']
        uk, inv = np.unique(key, return_inverse=True)
        b1 = np.full(len(uk), -np.inf); np.maximum.at(b1, inv[~deep], s[~deep])
        b2 = np.full(len(uk), -np.inf); np.maximum.at(b2, inv[deep], s[deep])
        fin = b1 + np.maximum(b2 - b1 - margin, 0)
        use2 = b2 - b1 > margin
        # chosen row per pair: best deep row if accepted else best base row
        sel = np.where(deep == use2[inv], s, -np.inf); od = np.lexsort((-sel, inv)); first = od[np.r_[True, inv[od][1:] != inv[od][:-1]]]
        R['ix'].append(z['ix'][uk // 2000]); R['cls'].append(uk % 2000); R['s'].append(fin)
        R['v'].append(z['S'][first, 0].astype(np.int32)); R['fl'].append(z['S'][first, 1])
        for k in PK: R[k].append(z[k][first])
    R = {k: np.concatenate(v) for k, v in R.items()}
    np.savez(os.path.join(OUT, f'feat_{split}.npz'), **R); print(split, len(R['s']), 'pairs')


def load_feat(split):
    z = np.load(os.path.join(OUT, f'feat_{split}.npz')); return {k: z[k] for k in z.files}


def per_image(F):
    od = np.argsort(F['ix'], kind='stable'); ix = F['ix'][od]; st = np.r_[0, np.where(np.diff(ix))[0] + 1, len(ix)]
    return {int(ix[st[i]]): od[st[i]:st[i + 1]] for i in range(len(st) - 1)}


def ana():
    from t13_erran import load
    import json, tmpl12_cal as tc
    d = load(['tmpl12']); F = load_feat('held'); pim = per_image(F)
    names = {}
    for x in json.load(open(P('out', 'tmpl9', 'assets', 'variants_meta.json')))['meta']:
        names.setdefault(int(x['species_id']), x['identifier'])
    C2D = tc.C2D; nm = lambda c: names.get(int(C2D[c]), str(c))
    tl, tcf, Ih = d['tl'], d['tc'], d['Ih']; wrong = np.where((Ih[:, 0] != tl) & (tcf > 0.99))[0]
    print('wrong (truth conf>0.99):', len(wrong))
    rows = []
    for i in wrong:
        r = pim.get(int(i)); p = int(Ih[i, 0]); t = int(tl[i])
        if r is None: rows.append((i, nm(t), nm(p), -1, np.nan, np.nan, tc.iou(t, p), np.nan, np.nan)); continue
        c = F['cls'][r]; s = F['s'][r]; o = np.argsort(-s)
        rank = int(np.where(c[o] == t)[0][0]) if (c == t).any() else 99
        st = s[c == t][0] if (c == t).any() else np.nan; sp = s[c == p][0] if (c == p).any() else np.nan
        sct = F['scale'][r][c == t][0] if (c == t).any() else np.nan; scp = F['scale'][r][c == p][0] if (c == p).any() else np.nan
        rows.append((i, nm(t), nm(p), rank, s.max() - st, sp - st, tc.iou(t, p), sct, scp))
    import pandas as pd
    df = pd.DataFrame(rows, columns=['img', 'true', 'pred', 'trank', 'gap_top', 'gap_pred', 'iou', 'sc_true', 'sc_pred'])
    df['pair'] = [' / '.join(sorted([a, b])) for a, b in zip(df.true, df.pred)]
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
    print(df.pair.value_counts().head(25))
    print('truth template rank counts', df.trank.value_counts().sort_index().to_dict())
    print('iou quantiles', df.iou.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
    df.to_csv(os.path.join(OUT, 'held_wrong.csv'), index=False)
    print(df.sort_values('pair').to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); g = ap.parse_args()
    if g.mode == 'feat':
        for s in ('held', 'test'): feat(s)
    elif g.mode == 'ana': ana()
