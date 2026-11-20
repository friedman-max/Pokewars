"""Build the private Kaggle dataset for the GPU template kernel (kaggle/tgpu/ds):
  masks.npz        out/tmpl5/assets masks (V,96,96) uint8
  cls_var.json     per class: list of mask variant ids (tmpl5 species_variants via class_to_dex_checked)
  vkind.npy        per variant kind (tmpl5_eval.vkind5)
  <split>.npz      in-scope images of the tmpl5 chunks (same order): X (n,32,32) uint8, ix (n,) index into pooled names,
                   chunk (n,), cand (n,32) pooled top-32 classes; tmpl5 start rows img (into X), cls, S, src.
  python -I tgpu_data.py"""
import os, sys, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from tmpl4_lib import pooled, images, P, A
from tmpl5_eval import vkind5

if __name__ == '__main__':
    out = P('kaggle', 'tgpu', 'ds'); os.makedirs(out, exist_ok=True); d = pooled()
    A5 = P('out', 'tmpl5', 'assets')
    c2d = np.load(os.path.join(A, 'class_to_dex_checked.npy'))
    spn = {int(k): v for k, v in json.load(open(os.path.join(A5, 'species_variants.json'))).items()}
    json.dump([spn.get(int(c2d[c]), []) for c in range(1025)], open(os.path.join(out, 'cls_var.json'), 'w'))
    np.save(os.path.join(out, 'vkind.npy'), vkind5())
    if not os.path.exists(os.path.join(out, 'masks.npz')):
        import shutil; shutil.copy(os.path.join(A5, 'masks.npz'), os.path.join(out, 'masks.npz'))
    for split in ['held', 'test']:
        names = d['hn'] if split == 'held' else d['tn']; I = d['Ih'] if split == 'held' else d['It']
        IX, CH, IMG, CLS, S, SRC = [], [], [], [], [], []; off = 0
        for f in sorted(glob.glob(P('out', 'tmpl5', f'{split}_[0-9][0-9][0-9].npz'))):
            z = np.load(f); ci = int(f[-7:-4])
            IX.append(z['ix']); CH.append(np.full(len(z['ix']), ci, np.int16)); IMG.append(z['img'] + off)
            CLS.append(z['cls']); S.append(z['S']); SRC.append(z['src']); off += len(z['ix'])
        ix = np.concatenate(IX); X = images(names[ix], 'train' if split == 'held' else 'test')
        np.savez_compressed(os.path.join(out, f'{split}.npz'), X=X, ix=ix, chunk=np.concatenate(CH), cand=I[ix, :32].astype(np.int16),
                            img=np.concatenate(IMG).astype(np.int32), cls=np.concatenate(CLS).astype(np.int16),
                            S=np.concatenate(S).astype(np.float32), src=np.concatenate(SRC).astype(np.int8))
        print(split, 'images', len(ix), 'rows', off and sum(len(s) for s in S), 'cand', I.shape, flush=True)
