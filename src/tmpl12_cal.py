"""tmpl12 calibration screen for the 2-source pool (committee + template source).
Template source = tmpl9 recipe build (tmpl7_eval.build7: beta / (1 + bk relu(blur - bt)), clip) with optional silhouette-IoU
softening: the template gap of class c to the top template class t is scaled by 1 - gam * clip01((IoU(c,t) - u0) / (1 - u0)),
IoU = max centred-mask IoU (48x48) over any variant pair (as tmpl10_err.py).  For each config 'beta:clip:bk:gam:u0' it writes the
source as tag --tag (probs/<tag>_*), then runs tmpl10_pool.py (std + cross-fit xfit0/xfit1).
  python tmpl12_cal.py --cfg tmpl10g/a2gx --tag tmpl12c --grid 0.5:7:2:0:0.9,0.5:7:2:0.5:0.85"""
import os, sys, argparse, json, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from tmpl_lib import pooled
import tmpl5_eval
from tmpl9_lib import vkind9
tmpl5_eval.vkind5 = vkind9
import tmpl7_eval as t7
from tmpl5_eval import rerank
from tmpl4_eval import proxy
from pipeline import P

C2D = np.load(P('out', 'provenance', 'assets', 'class_to_dex_checked.npy'))
SP9 = {int(k): v for k, v in json.load(open(P('out', 'tmpl9', 'assets', 'species_variants.json'))).items()}
MM = None; CM = {}; IOU = {}


def cmask(c):
    global MM
    if c not in CM:
        if MM is None: MM = np.load(P('out', 'tmpl9', 'assets', 'masks.npz'))['masks']
        out = []
        for v in SP9[int(C2D[c])]:
            m = MM[v].astype(np.float32); m = m / max(float(m.max()), 1e-6); ys, xs = np.nonzero(m > 0.5)
            if not len(ys): continue
            b = np.roll(np.roll(m > 0.5, 48 - int(round(ys.mean())), 0), 48 - int(round(xs.mean())), 1)
            out.append(b.reshape(48, 2, 48, 2).mean((1, 3)).ravel() > 0.5)
        A = np.array(out, np.float32).reshape(-1, 2304); CM[c] = (A, A.sum(1))
    return CM[c]


def iou(a, b):
    k = (min(a, b), max(a, b))
    if k not in IOU:
        (A, na), (B, nb) = cmask(a), cmask(b)
        if not len(A) or not len(B): IOU[k] = 0.0
        else: I = A @ B.T; IOU[k] = float((I / np.maximum(na[:, None] + nb[None] - I, 1)).max())
    return IOU[k]


def build(split, d, Fd, beta, clip, bk, gam, u0, bt=0.9):
    I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
    IR = I.copy(); LR = L.copy().astype(np.float32); need = np.where(np.exp(L[:, 0]) < 0.99)[0]
    for im in need:
        c, s = Fd[int(im)]; bb = t7.IMP[int(im)][0]; b = beta / (1.0 + bk * max(bb - bt, 0.0))
        dd = s - s.max()
        if gam > 0:
            t = int(c[s.argmax()]); lim = -clip / max(1 - gam, 0.05)
            for j in np.where((dd < 0) & (dd > lim))[0]:
                u = iou(int(c[j]), t)
                if u > u0: dd[j] *= 1 - gam * min((u - u0) / (1 - u0), 1.0)
        r = rerank(L[im], I[im], c, b * np.maximum(dd, -clip)); o = np.argsort(-r)
        IR[im] = I[im][o]; LR[im] = r[o]
    return IR, LR


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cfg', default='tmpl10g/a2gx'); ap.add_argument('--tag', default='tmpl12c'); ap.add_argument('--cfg2', default='')
    ap.add_argument('--grid', default='0.5:7:2:0:0.9'); ap.add_argument('--Ts', default='0.9,1.0'); ap.add_argument('--variants', default='std,xfit0,xfit1')
    g = ap.parse_args(); d = pooled(); root, cfg = g.cfg.split('/'); vp = [0, 0, 2, 2, 0, 0, 0, 1, 1, 0, 0]
    Fd, IMP = {}, {}
    for s in ('held', 'test'): t7.IMP.clear(); Fd[s] = t7.feats7(s, root, cfg, 1.2, vp, 'as_=200'); IMP[s] = dict(t7.IMP)
    Fd2 = {}
    if g.cfg2:   # deeper-search fits: per pair score s1 + mix * (s2 - s1) (mix field 6; 'm<x>' = s1 + relu(s2 - s1 - x))
        r2, c2 = g.cfg2.split('/'); IMP2 = dict(t7.IMP)
        for s in ('held', 'test'): Fd2[s] = t7.feats7(s, r2, c2, 1.2, vp, 'as_=200')
        t7.IMP.clear(); t7.IMP.update(IMP2)
    for gr in g.grid.split(','):
        f = gr.split(':'); beta, clip, bk, gam, u0 = map(float, f[:5]); mix = f[5] if len(f) > 5 else None
        for split in ('held', 'test'):
            F = Fd[split]
            if mix is not None:
                F = {}
                for im, (c, s1) in Fd[split].items():
                    c2, s2 = Fd2[split][im]; m2 = dict(zip(c2.tolist(), s2.tolist())); d2 = np.array([m2[x] for x in c.tolist()]) - s1
                    assert (d2 > -1e-3).all()
                    F[im] = (c, s1 + (np.maximum(d2 - float(mix[1:]), 0) if mix[0] == 'm' else float(mix) * d2))
            t7.IMP.clear(); t7.IMP.update(IMP[split]); IR, LR = build(split, d, F, beta, clip, bk, gam, u0); tag = 'unl' if split == 'held' else 'test'
            if split == 'held': px = proxy(d, IR, LR)
            np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
            pd.DataFrame({'image': d['hn'] if split == 'held' else d['tn']}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        out = subprocess.run([sys.executable, 'tmpl10_pool.py', '--tags', g.tag, '--variants', g.variants, '--Ts', g.Ts],
                             capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__))).stdout
        print(f'== {gr}  proxy {px}\n' + '\n'.join(out.strip().split('\n')[1:]), flush=True)
