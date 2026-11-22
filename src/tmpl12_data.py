"""tmpl12 GPU deep-search inputs (kaggle/tgpu/ds/deep_<split>.npz) from the merged tmpl10g/a2gx fits.
In-gap pairs = (image, class) whose best a2gx score (ll + 1.2 erase - vpen - shear pen, tmpl9 recipe) is within --gap of the image best.
For them the kernel job deep:<split>:a2:R<r>:N<n> runs a coarse search over ALL mask variants (cls_var + cls_var_new), drops starts
already fitted (ex_*), keeps the best N new ones and adds the explicit jitter starts js_* (perturbations of the pair's best fit
and of its best fit on a second variant).  Fields (img = index into ds <split>.npz X):
  pairs (Q,2) int32 [img, cls]; js_img, js_cls, js_S (J,6); ex_img, ex_S (E,6) existing starts of the in-gap pairs.
  python -I tmpl12_data.py [--gap 20 --nj1 6 --nj2 2]"""
import os, sys, argparse, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from pipeline import P

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--gap', type=float, default=20); ap.add_argument('--nj1', type=int, default=6)
    ap.add_argument('--nj2', type=int, default=2); ap.add_argument('--root', default='tmpl10g/a2gx')
    g = ap.parse_args(); rng = np.random.default_rng(12)
    vk = vkind9(); vp = np.asarray([0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0], np.float32); o = t7.parse_pen('as_=200')
    for split in ['held', 'test']:
        ds = np.load(P('kaggle', 'tgpu', 'ds', f'{split}.npz')); ch = ds['chunk']
        PR, JI, JC, JS, EI, ES = [], [], [], [], [], []
        for f in sorted(glob.glob(P('out', *g.root.split('/'), f'{split}_[0-9][0-9][0-9].npz'))):
            c = int(f[-7:-4]); off = int(np.where(ch == c)[0].min()); z = np.load(f)
            assert np.array_equal(ds['ix'][off:off + len(z['ix'])], z['ix'])
            s = z['ll'] + 1.2 * z['erase'] - vp[vk[z['S'][:, 0].astype(np.int64)]] - t7.penfun(z, o)
            img = z['img'].astype(np.int64); key = img * 2000 + z['cls']
            od = np.lexsort((-s, key)); fk = od[np.r_[True, key[od][1:] != key[od][:-1]]]   # best row per pair
            pb = s[fk]; pim = img[fk]; imax = np.full(img.max() + 1, -np.inf); np.maximum.at(imax, pim, pb)
            sel = fk[pb >= imax[pim] - g.gap]; inpair = np.isin(key, key[sel])
            PR.append(np.c_[img[sel] + off, z['cls'][sel]]); EI.append(img[inpair] + off); ES.append(z['S'][inpair])
            # second-variant best rows
            v = z['S'][:, 0].astype(np.int64); sec = []
            for r in sel:
                m = np.where((key == key[r]) & (v != v[r]))[0]
                if len(m): sec.append(m[s[m].argmax()])
            for rows, nj in ((sel, g.nj1), (np.array(sec, np.int64), g.nj2)):
                if not len(rows) or nj == 0: continue
                rr = np.repeat(rows, nj); n = len(rr)
                S = np.c_[z['S'][rr, 0], z['S'][rr, 1], np.clip(z["ang"][rr] + rng.normal(0, 7, n), -94, 94),
                          np.clip(z['scale'][rr] * np.exp(rng.normal(0, 0.08, n)), 0.63, 1.44),
                          np.clip(z['tx'][rr] + rng.normal(0, 1.3, n), -8.9, 8.9), np.clip(z['ty'][rr] + rng.normal(0, 1.3, n), -8.9, 8.9)]
                JI.append(img[rr] + off); JC.append(z['cls'][rr]); JS.append(S.astype(np.float32))
        out = dict(pairs=np.concatenate(PR).astype(np.int32), js_img=np.concatenate(JI).astype(np.int32), js_cls=np.concatenate(JC).astype(np.int16),
                   js_S=np.concatenate(JS), ex_img=np.concatenate(EI).astype(np.int32), ex_S=np.concatenate(ES).astype(np.float32))
        np.savez_compressed(P('kaggle', 'tgpu', 'ds', f'deep_{split}.npz'), **out)
        print(split, {k: v.shape for k, v in out.items()}, flush=True)
