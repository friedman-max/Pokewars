"""t14: CPU check of tgpu_lib.refine_t cfg p2 (antialiased renderer) against tmpl8_lib.refine8 cfg p2 on the first --nimg held images
of out/tmpl5/held_000.npz (same starts):  NT=2 python -I t14_check.py --nimg 20"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, torch
from tmpl4_lib import pooled, images, P
import tgpu_lib as G
from tmpl8_lib import refine8
from tmpl8_run import CFG as C8
from tgpu_check import compare

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nimg', type=int, default=20); g = ap.parse_args()
    d = pooled(); z = np.load(P('out', 'tmpl5', 'held_000.npz')); m = z['img'] < g.nimg
    img, cls, S = z['img'][m], z['cls'][m], z['S'][m]; X = images(d['hn'][z['ix'][:g.nimg]], 'train')
    M = np.load(P('out', 'tmpl5', 'assets', 'masks.npz'))['masks']
    t0 = time.time(); l0, p0 = refine8(X, img, S, M, **C8['p2']); print(f'refine8 p2 {time.time() - t0:.0f}s', flush=True)
    t0 = time.time(); l1, p1 = G.refine_t(X, img, S, M, 'cpu', **G.CFG['p2']); print(f'tgpu p2 {time.time() - t0:.0f}s', flush=True)
    compare('tgpu p2 vs refine8 p2', dict(ll=l0, erase=p0['erase']), l1, p1['erase'], img, cls)
    la, pa = G.refine_t(X, img, S, M, 'cpu', **G.CFG['a2'])
    sa, sp = la + 1.2 * pa['erase'], l1 + 1.2 * p1['erase']
    print('p2 - a2 per-row score: mean %.2f median %.2f' % ((sp - sa).mean(), np.median(sp - sa)))
