"""Import GPU kernel outputs (kaggle/tgpu) and build pooled-format template sources.
  import:  python -I tgpu_eval.py import --job <dir>/refit_held_s.npz --name s     -> out/tgpu/<name>/<split>_<chunk>.npz
           (same chunking / fields as out/tmpl6|tmpl7/<cfg>/, so tmpl7_eval.py --root tgpu --cfg <name> also works)
  compare: python -I tgpu_eval.py compare --name s --ref tmpl7/s [--split held]   (max |d ll|, |d erase|, argmax class)
  build:   python -I tgpu_eval.py build --name big1 --tag tgpua --lam 1.2 --beta 0.5 --clip 7 --bt 0.9 --bk 2 --pen as_=200
           [--test_from tmpl7sh]  (held source from out/tgpu/<name>; test copied from --test_from when the split is absent)"""
import os, sys, argparse, glob, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tmpl4_lib import pooled, P
from tmpl4_eval import proxy
import tmpl7_eval as T7
import pandas as pd

PK = ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps', 'aniso']


def do_import(job, name, split=None):
    z = np.load(job); split = split or ('held' if 'held' in os.path.basename(job) else 'test')
    ds = np.load(P('kaggle', 'tgpu', 'ds', f'{split}.npz')); ch, ix = ds['chunk'], ds['ix']
    od = P('out', 'tgpu', name); os.makedirs(od, exist_ok=True); img = z['img']
    for c in np.unique(ch):
        rows = np.where(ch == c)[0]; a, b = rows.min(), rows.max() + 1; m = (img >= a) & (img < b)
        np.savez(os.path.join(od, f'{split}_{c:03d}.npz'), ix=ix[a:b], img=(img[m] - a).astype(np.int32), cls=z['cls'][m], S=z['S'][m],
                 src=z['src'][m], ll=z['ll'][m], erase=z['erase'][m].astype(np.float32), **{k: z[k][m].astype(np.float32) for k in PK})
    print(f'imported {job} -> {od} ({len(img)} rows, {len(np.unique(ch))} chunks; kernel fit time {float(z["sec"]):.0f}s)')


def compare(name, ref, split, lam=1.2):
    D = []; agree = []
    for f in sorted(glob.glob(P('out', 'tgpu', name, f'{split}_[0-9][0-9][0-9].npz'))):
        if not os.path.exists(P('out', ref, os.path.basename(f))): continue
        a = np.load(f); r = np.load(P('out', ref, os.path.basename(f)))
        n = len(r['S']); assert np.array_equal(a['S'][:n], r['S']) and np.array_equal(a['img'][:n], r['img'])
        D.append(np.stack([a['ll'][:n] - r['ll'], a['erase'][:n] - r['erase']], 1))
        for s, z in ((a['ll'][:n] + lam * a['erase'][:n], a), (r['ll'] + lam * r['erase'], r)):
            key = z['img'][:n].astype(np.int64) * 2000 + z['cls'][:n]; o = np.lexsort((-s, z['img'][:n])); f0 = o[np.r_[True, np.diff(z['img'][:n][o]) != 0]]
            agree.append(z['cls'][:n][f0])
    D = np.abs(np.concatenate(D)); am = [np.mean(agree[i] == agree[i + 1]) for i in range(0, len(agree), 2)]
    w = [len(agree[i]) for i in range(0, len(agree), 2)]
    print(f'{name} vs {ref} [{split}]: rows {len(D)} max|dll| {D[:, 0].max():.4f} p99 {np.quantile(D[:, 0], .99):.4f} p999 {np.quantile(D[:, 0], .999):.4f} '
          f'mean {D[:, 0].mean():.5f} | max|derase| {D[:, 1].max():.4f} p99 {np.quantile(D[:, 1], .99):.4f} mean {D[:, 1].mean():.5f} | '
          f'image argmax class (ll+{lam}e) agree {np.average(am, weights=w):.5f} of {sum(w)}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['import', 'compare', 'build'])
    ap.add_argument('--job'); ap.add_argument('--name'); ap.add_argument('--ref'); ap.add_argument('--split', default='held')
    ap.add_argument('--tag'); ap.add_argument('--lam', type=float, default=1.2); ap.add_argument('--beta', type=float, default=0.5)
    ap.add_argument('--clip', type=float, default=7.0); ap.add_argument('--bt', type=float, default=0.9); ap.add_argument('--bk', type=float, default=2.0)
    ap.add_argument('--pen', default=''); ap.add_argument('--vpen', default='0,0,2,2,0,0,0'); ap.add_argument('--test_from', default='tmpl7sh')
    ap.add_argument('--eval', action='store_true')
    g = ap.parse_args()
    if g.mode == 'import': do_import(g.job, g.name); raise SystemExit
    if g.mode == 'compare': compare(g.name, g.ref, g.split, g.lam); raise SystemExit
    d = pooled(); vp = [float(v) for v in g.vpen.split(',')]
    for split in ['held', 'test']:
        tag = 'unl' if split == 'held' else 'test'
        if not glob.glob(P('out', 'tgpu', g.name, f'{split}_*.npz')):
            if g.eval: continue
            for ext in ['_top32.npz', '_names.csv']: shutil.copy(P('probs', f'{g.test_from}_{tag}{ext}'), P('probs', f'{g.tag}_{tag}{ext}'))
            print(f'{split}: copied {g.test_from} source'); continue
        Fd = T7.feats7(split, 'tgpu', g.name, g.lam, vp, g.pen); IR, LR = T7.build7(split, d, g.beta, g.clip, Fd, g.bt, 1.0, bk=g.bk)
        if split == 'held': print('held proxy:', proxy(d, IR, LR), flush=True)
        if g.eval: continue
        names = d['hn'] if split == 'held' else d['tn']
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        print(split, 'written', g.tag)
