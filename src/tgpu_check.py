"""CPU correctness check of tgpu_lib.refine_t against the stored CPU fits (out/tmpl6/a2, out/tmpl7/s) on the first
--nimg held images of out/tmpl5/held_000.npz: max |d ll|, max |d erase|, per-(image, class) score argmax agreement.
  NT=1 python -I tgpu_check.py --nimg 50 [--orig]   (--orig also re-runs tmpl6/7 refine for a same-machine reference)"""
import os, sys, argparse, time
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from tmpl4_lib import pooled, images, P
import tgpu_lib as G


def cls_argmax(img, cls, s):
    """per image: class with the max over starts of s."""
    out = {}
    for i, c, v in zip(img.tolist(), cls.tolist(), s.tolist()):
        if i not in out or v > out[i][1]: out[i] = (c, v)
    return {i: c for i, (c, v) in out.items()}


def compare(name, ref, ll, er, img, cls):
    dl = np.abs(ll - ref['ll'][:len(ll)]); de = np.abs(er - ref['erase'][:len(ll)]); dt = np.abs(ll + 1.2 * er - ref['ll'][:len(ll)] - 1.2 * ref['erase'][:len(ll)])
    a1 = cls_argmax(img, cls, ll + 1.2 * er); a0 = cls_argmax(img, cls, ref['ll'][:len(ll)] + 1.2 * ref['erase'][:len(ll)])
    agree = np.mean([a1[i] == a0[i] for i in a0])
    print(f'{name}: rows {len(ll)} max|dll| {dl.max():.4f} (p99 {np.quantile(dl, .99):.4f}, mean {dl.mean():.5f}) '
          f'max|derase| {de.max():.4f} (p99 {np.quantile(de, .99):.4f}) max|d(ll+1.2e)| {dt.max():.4f}; argmax class agree {agree:.4f} ({len(a0)} imgs)', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nimg', type=int, default=50); ap.add_argument('--orig', action='store_true')
    ap.add_argument('--cfgs', default='a2,s')
    g = ap.parse_args(); torch.set_num_threads(int(os.environ.get('NT', '1')))
    d = pooled(); z = np.load(P('out', 'tmpl5', 'held_000.npz')); m = z['img'] < g.nimg
    img, cls, S = z['img'][m], z['cls'][m], z['S'][m]
    X = images(d['hn'][z['ix'][:g.nimg]], 'train')
    M = np.load(P('out', 'tmpl5', 'assets', 'masks.npz'))['masks']
    for cfg in g.cfgs.split(','):
        ref = np.load(P('out', 'tmpl6' if cfg == 'a2' else 'tmpl7', cfg, 'held_000.npz'))
        ref = {k: ref[k][m] for k in ['S', 'll', 'erase']}; assert np.array_equal(ref['S'], S)
        t0 = time.time(); ll, par = G.refine_t(X, img, S, M, 'cpu', **G.CFG[cfg])
        print(f'[{cfg}] tgpu cpu {time.time() - t0:.0f}s', flush=True)
        compare(f'[{cfg}] tgpu vs stored', ref, ll, par['erase'], img, cls)
        if g.orig:
            t0 = time.time()
            if cfg == 'a2':
                from tmpl6_lib import refine6; from tmpl6_run import CFG as C6; l0, p0 = refine6(X, img, S, M, **C6['a2'])
            else:
                from tmpl7_lib import refine7; from tmpl7_run import CFG as C7; l0, p0 = refine7(X, img, S, M, **C7['s'])
            print(f'[{cfg}] orig cpu {time.time() - t0:.0f}s', flush=True)
            compare(f'[{cfg}] orig rerun vs stored', ref, l0, p0['erase'], img, cls)
            compare(f'[{cfg}] tgpu vs orig rerun', dict(ll=l0, erase=p0['erase']), ll, par['erase'], img, cls)
