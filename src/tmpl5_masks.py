"""tmpl5 mask set = provenance masks (out/provenance/assets) + PokeAPI sprites missing from it (downloaded to
out/tmpl5/sprites_new: HOME female (home/female/<id>.png), cosmetic-form artwork/HOME (e.g. 201-b Unown letters,
585-summer, 666-*, 869-*), same silhouette convention as out/provenance/scripts/build_masks.py.
  python -I tmpl5_masks.py  -> out/tmpl5/assets/{masks.npz, variants_meta.json, species_variants.json}
New kinds: 'homef' (female HOME), 'oaf'/'homecf' (cosmetic form artwork / HOME)."""
import os, sys, json, numpy as np, pandas as pd
from PIL import Image
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, 'out', 'provenance', 'assets'); O = os.path.join(ROOT, 'out', 'tmpl5', 'assets'); os.makedirs(O, exist_ok=True)
SD = os.path.join(ROOT, 'out', 'tmpl5', 'sprites_new'); S = 96


def sil(path):
    im = Image.open(path); im.load()
    if im.size[0] > 2000 or im.size[1] > 2000: return None
    a = np.array(im.convert('RGBA'))[..., 3].astype(np.float32) / 255
    ys, xs = np.where(a > 0.5)
    if len(ys) < 20: return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape; L = max(h, w)
    c = np.zeros((L, L), np.float32); c[(L - h) // 2:(L - h) // 2 + h, (L - w) // 2:(L - w) // 2 + w] = a
    return np.array(Image.fromarray((c * 255).astype(np.uint8)).resize((S, S), Image.LANCZOS))


if __name__ == '__main__':
    M0 = np.load(os.path.join(A, 'masks.npz'))['masks']; meta = json.load(open(os.path.join(A, 'variants_meta.json')))['meta']
    p = pd.read_csv(os.path.join(ROOT, 'data', 'pokeapi', 'pokemon.csv')); sp = dict(zip(p['id'], p['species_id']))
    new, nm = [], []
    for f in sorted(os.listdir(SD)):
        pre, rest = f[:-4].split('_', 1); pid = int(rest.split('-')[0]); form = rest[len(str(pid)):].lstrip('-')
        if pid not in sp: print('skip', f); continue
        m = sil(os.path.join(SD, f))
        if m is None: print('bad', f); continue
        # drop exact duplicates of an existing variant of the same species (e.g. type forms with identical silhouettes)
        kind = 'homef' if pre == 'homef' else ('oacf' if pre == 'oa' else 'homecf')
        new.append(m); nm.append(dict(kind=kind, pokemon_id=pid, species_id=int(sp[pid]), identifier=rest, is_default=0, file=f))
    M = np.concatenate([M0, np.stack(new)]); V0 = len(M0)
    spv = {}
    for x in meta: spv.setdefault(x['species_id'], []).append(x['vid'])
    keep = 0
    for k, x in enumerate(nm):
        v = V0 + k; old = spv.get(x['species_id'], [])
        dmin = min([np.abs(M[v].astype(np.float32) - M[o]).mean() for o in old] or [999])
        x['vid'] = v; x['dmin'] = float(dmin); meta.append(x)
        if dmin < 2.0: continue          # silhouette already present (mean abs diff < 2/255)
        spv.setdefault(x['species_id'], []).append(v); keep += 1
    np.savez_compressed(os.path.join(O, 'masks.npz'), masks=M)
    json.dump(dict(meta=meta, size=S), open(os.path.join(O, 'variants_meta.json'), 'w'))
    json.dump({str(k): v for k, v in spv.items()}, open(os.path.join(O, 'species_variants.json'), 'w'))
    print('masks', M.shape, 'new', len(nm), 'kept (distinct silhouette)', keep)
