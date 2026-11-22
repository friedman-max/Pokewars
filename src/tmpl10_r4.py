"""tmpl10: 4 coarse starts (instead of 2) for the tmpl9 Sugimori variants on TEST, reusing the R=2 fits.
The R=2 starts are the first 2 of the R=4 starts (checked), so only starts 3-4 are fitted:
  python tmpl10_r4.py starts   -> out/tmpl9/nvs_R34_g100_sg_rg_sg_rb_sg_gs/test_NNN.npz (starts 3,4 of every pair)
  NT=1 python tmpl9_newv.py fit test --cfg a1 --R 34 --gap 100 --sets sg_rg,sg_rb,sg_gs --odir nv_sg100x34 --rev 0|1
     ('R34' only names the precomputed starts dir; every chunk has a starts file so coarse4 is never called)
  python tmpl10_r4.py merge    -> out/tmpl9/a2sg100r4x/{held,test}_NNN.npz : held = a2sg100 (R=4 held merge, copied),
                                  test = a2sg100r2 + nv_sg100x34 rows within 100 nats (pair gap vs the tmpl8 a2nv30 base)."""
import os, sys, glob, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
from tmpl9_newv import pair_gap

SETS = 'sg_rg_sg_rb_sg_gs'
S4, SX = P('out', 'tmpl9', f'nvs_R4_g100_{SETS}'), P('out', 'tmpl9', f'nvs_R34_g100_{SETS}')
if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'starts':
        os.makedirs(SX, exist_ok=True)
        for f in sorted(glob.glob(os.path.join(S4, 'test_*.npz'))):
            z = np.load(f); k = np.arange(len(z['img'])) % 4 >= 2
            np.savez(os.path.join(SX, os.path.basename(f)), img=z['img'][k], cls=z['cls'][k], S=z['S'][k])
        print('starts written', len(glob.glob(os.path.join(SX, 'test_*.npz'))))
    elif mode == 'merge':
        O = P('out', 'tmpl9', 'a2sg100r4x'); os.makedirs(O, exist_ok=True)
        for f in sorted(glob.glob(P('out', 'tmpl9', 'a2sg100', 'held_*.npz'))): shutil.copy(f, O)
        fs = sorted(glob.glob(P('out', 'tmpl5', 'test_[0-9][0-9][0-9].npz'))); miss = 0
        for f in fs:
            b = os.path.basename(f); fn = P('out', 'tmpl9', 'nv_sg100x34', b)
            if not os.path.exists(fn): print('missing', b); miss += 1; continue
            zb = np.load(P('out', 'tmpl9', 'a2sg100r2', b)); zn = np.load(fn); assert (zb['ix'] == zn['ix']).all()
            pg = pair_gap(np.load(P('out', 'tmpl8', 'a2nv30', b)))
            keep = np.array([pg.get((int(i), int(c)), -1e9) >= -100 for i, c in zip(zn['img'], zn['cls'])], bool)
            o = {k: np.concatenate([zb[k], zn[k][keep]]) for k in zb.files if k != 'ix'}
            np.savez(os.path.join(O, b), ix=zb['ix'], **o); print(b, len(zb['ll']), '+', keep.sum(), flush=True)
        if miss: sys.exit(1)
