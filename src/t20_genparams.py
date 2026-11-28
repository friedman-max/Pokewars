"""t20: calibrated synthetic-generator parameters for the t20 CNN (kaggle/cnn20/kernel.py).
style table = the t18 labeled wide-box truth fits (out/t18/labfit_a2_*.npz, 4100 images): joint rows of
  [flip, ang, scale, aniso, shear, tx, ty, blur, fg, bg, sig, eps, sp] (sp = per-image salt+pepper rate measured on the image),
  so the generator keeps the tier correlations (noise / blur / contrast / rotation co-vary).
variant table = per class, P(variant) from kind usage rates in the labfit truth fits (rate of kind k = uses / (4 x classes having k)),
  times (1 + 3 x labfit uses of that exact variant) within the kind.
  python -I t20_genparams.py   -> kaggle/synth_ds/{gen.npz, dataset-metadata.json}"""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
from tmpl9_lib import vkind9
import tmpl12_cal as tc

Z = [np.load(f) for f in sorted(glob.glob(P('out', 't18', 'labfit_a2_[0-9].npz')))]
z = {k: np.concatenate([q[k] for q in Z]) for k in Z[0].files}
X = np.load(P('data', 'images', 'train_u8.npy'), mmap_mode='r'); x = np.stack([np.asarray(X[i]) for i in z['i']]).reshape(len(z['i']), -1)
cnt = lambda v: (x == v).sum(1).astype(np.float64)
sp = np.clip(cnt(25) - (cnt(24) + cnt(26)) / 2 + cnt(245) - (cnt(244) + cnt(246)) / 2, 0, None) / 1024
ok = (z['scale'] > 0.5) & (z['scale'] < 1.8) & (z['blur'] < 2.4) & (np.abs(z['tx']) < 12) & (np.abs(z['ty']) < 12) & (np.abs(z['shear']) < 0.6) \
     & (z['fg'] < z['bg'] - 20)
print('style rows', len(sp), 'kept', ok.sum(), 'sp pct', np.percentile(sp, [5, 50, 95]).round(4))
S = np.stack([z['flip'], z['ang'], z['scale'], z['aniso'], z['shear'], z['tx'], z['ty'], z['blur'], z['fg'], z['bg'], z['sig'], z['eps'], sp], 1)[ok]
vk = vkind9(); cls_var = [list(tc.SP9[int(tc.C2D[c])]) for c in range(1025)]
uses = np.bincount(z['v'], minlength=len(vk)); ku = np.bincount(vk[z['v']], minlength=vk.max() + 1).astype(float)
kc = np.zeros_like(ku)
for c in range(1025):
    for k in set(vk[cls_var[c]].tolist()): kc[k] += 4
rate = (ku + 0.05) / np.maximum(kc, 1); print('kind rates', rate.round(3))
VC, VV, VW = [], [], []
for c in range(1025):
    vs = np.array(cls_var[c]); k = vk[vs]; w = np.zeros(len(vs))
    for kk in np.unique(k):
        m = k == kk; u = 1 + 3 * uses[vs[m]]; w[m] = rate[kk] * u / u.sum()
    w = w / w.sum(); VC += [c] * len(vs); VV += vs.tolist(); VW += (w / 1025).tolist()
od = P('kaggle', 'synth_ds'); os.makedirs(od, exist_ok=True)
np.savez_compressed(os.path.join(od, 'gen.npz'), style=S.astype(np.float32), cols=np.array(['flip', 'ang', 'scale', 'aniso', 'shear', 'tx', 'ty', 'blur', 'fg', 'bg', 'sig', 'eps', 'sp']),
                    vc=np.array(VC, np.int16), vv=np.array(VV, np.int32), vw=np.array(VW, np.float64))
json.dump({'title': 'pokewars-synth-gen', 'id': 'friedmanmaxcornell/pokewars-synth-gen', 'licenses': [{'name': 'CC0-1.0'}]}, open(os.path.join(od, 'dataset-metadata.json'), 'w'))
print('entries', len(VC), 'style', S.shape, 'cols means', S.mean(0).round(3))
