"""Write a tmpl6 pooled-format source from out/tmpl6/<cfg>/<split>_*.npz (tmpl6_run): per (image, class) score
s = max over starts of ll + lam * erase - vpen[kind] (ll already includes the in-fit edge-variance term; erase is the
U{2..9} erasure marginal of the erasure-aware fit), template add beta * max(s - max s, -clip) on the pooled posterior for
in-scope images (same as tmpl5_eval.build5).
  python tmpl6_eval.py --cfg a --tag tmpl6a --beta 0.4 --clip 7 --lam 1.0 [--eval] [--held_only]
--held_only copies the tmpl5 test source (screening: held then reads tmpl5 test exclusions, as the 0.6019 baseline)."""
import os, sys, argparse, shutil, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl4_eval import proxy
from tmpl5_eval import vkind5, build5
import pandas as pd


def feats6(split, cfg, lam, vpen, nonew=False):
    vk = vkind5(); vp = np.asarray(vpen, np.float32); D = {}
    fs = sorted(glob.glob(P('out', 'tmpl6', cfg, f'{split}_[0-9][0-9][0-9].npz')))
    n5 = len(glob.glob(P('out', 'tmpl5', f'{split}_[0-9][0-9][0-9].npz'))); assert len(fs) == n5, f'{cfg} {split}: {len(fs)}/{n5} chunks'
    for f in fs:
        z = np.load(f); s = z['ll'] + lam * z['erase'] - vp[vk[z['S'][:, 0].astype(np.int64)]]
        if nonew: s = np.where(z['src'] == 1, -1e18, s)
        key = z['img'].astype(np.int64) * 2000 + z['cls']; o = np.lexsort((-s, key)); key, s2 = key[o], s[o]
        first = np.r_[True, key[1:] != key[:-1]]
        for kk, sv in zip(key[first], s2[first]):
            im = int(z['ix'][kk // 2000]); D.setdefault(im, {})[int(kk % 2000)] = sv
    return {im: (np.array(list(e.keys())), np.array(list(e.values()), np.float64)) for im, e in D.items()}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='a'); ap.add_argument('--tag', default=None)
    ap.add_argument('--beta', type=float, default=0.4); ap.add_argument('--clip', type=float, default=7.0)
    ap.add_argument('--lam', type=float, default=1.0); ap.add_argument('--vpen', default='0,0,2,2'); ap.add_argument('--newpen', default='0,0,0')
    ap.add_argument('--grid', action='store_true', help='print held proxy over a beta/clip/lam grid')
    ap.add_argument('--held_only', action='store_true'); ap.add_argument('--eval', action='store_true')
    g = ap.parse_args(); d = pooled()
    vp = [float(v) for v in g.vpen.split(',')] + [float(v) for v in g.newpen.split(',')]
    if g.grid:
        for lam in (0.9, 1.0, 1.1, 1.25):
            Fd = feats6('held', g.cfg, lam, vp)
            for beta in (0.3, 0.35, 0.4, 0.5):
                for clip in (6.0, 7.0, 8.0):
                    IR, LR = build5('held', d, beta, clip, Fd); print(f'lam {lam} beta {beta} clip {clip}:', proxy(d, IR, LR), flush=True)
        raise SystemExit
    for split in ['held', 'test']:
        tag = 'unl' if split == 'held' else 'test'
        if split == 'test' and (g.held_only or g.eval):
            if g.eval: break
            for ext in ['_top32.npz', '_names.csv']: shutil.copy(P('probs', f'tmpl5_test{ext}'), P('probs', f'{g.tag}_test{ext}'))
            print('test: copied tmpl5 test source (screening)'); continue
        Fd = feats6(split, g.cfg, g.lam, vp); IR, LR = build5(split, d, g.beta, g.clip, Fd)
        if split == 'held': print('held proxy:', proxy(d, IR, LR), flush=True)
        if g.eval: continue
        names = d['hn'] if split == 'held' else d['tn']
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        print(split, 'written')
