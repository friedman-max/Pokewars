"""tmpl9 mirror check on held: for every held (image, TRUE class) pair whose starts in the merged fits (out/tmpl9/<cfg>) all
share one flip, refit the best start with the opposite template flip (two starts: same angle/tx, and angle -> -angle, tx -> -tx) with refine8 cfg a1 and compare
s = ll + 1.2 erase with the pair's best.  Large positive gains would mean the coarse search misses mirrored renderings.
  NT=1 python tmpl9_flip.py [--cfg a2sg100r2]  -> out/tmpl9/flip_<cfg>.npz"""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl8_lib import refine8
from tmpl8_run import CFG
from tmpl9_lib import variants9

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cfg', default='a2sg100r2'); g = ap.parse_args()
    d = pooled(); t, _ = truth_held(d['hn']); _, M = variants9()
    rows = []
    for f in sorted(glob.glob(P('out', 'tmpl9', g.cfg, 'held_*.npz'))):
        z = np.load(f); s = z['ll'] + 1.2 * z['erase']; ix = z['ix']; tr = t[ix[z['img']]] == z['cls']
        for i in np.unique(z['img'][tr]):
            m = np.where(tr & (z['img'] == i))[0]; fl = z['S'][m, 1]
            if (fl > 0).any() and (fl < 0).any(): continue
            b = m[np.argmax(s[m])]
            for sg in (1, -1):   # same pose / mirrored pose, opposite template flip
                S = z['S'][b].copy(); S[1] = -S[1]; S[2] = sg * z['ang'][b]; S[3] = z['scale'][b]; S[4] = sg * z['tx'][b]; S[5] = z['ty'][b]
                rows.append((ix[i], s[b], S))
    hi = np.array([r[0] for r in rows]); s0 = np.array([r[1] for r in rows]); S = np.array([r[2] for r in rows], np.float32)
    X = images(d['hn'][hi], 'train'); ll, par = refine8(X, np.arange(len(hi)), S, M, **CFG['a1']); s1 = ll + 1.2 * par['erase']
    s1 = np.maximum(s1[0::2], s1[1::2]); hi, s0 = hi[0::2], s0[0::2]
    gn = s1 - s0; np.savez(P('out', 'tmpl9', f'flip_{g.cfg}.npz'), hi=hi, s0=s0, s1=s1, S=S)
    print('pairs', len(hi), 'mirror gain pct 50/90/99', np.percentile(gn, [50, 90, 99]).round(1), '>5:', int((gn > 5).sum()), '>20:', int((gn > 20).sum()))
