"""tmpl8 mask set = tmpl5 masks (out/tmpl5/assets) + Gen I/II GAME-VERSION sprites (PokeAPI sprites repo,
sprites/pokemon/versions/generation-{i,ii}/<ver>/transparent[/back]/<id>.png; sparse checkout in /home/user/pokeapi/sprites).
Finding (tmpl8, out/tmpl8): clean real images of Gen 1/2 species often match none of oa/home/fd/bd (survey_11: gross misfit in
18% of Gen 1 and 8% of Gen 2 images vs ~1% for later gens; Gen 1 = 15% of classes but 44% of held errors); e.g. red-blue
Hitmonlee/Hitmonchan and yellow Mankey fit those images.  Same silhouette convention as tmpl5_masks.sil.
  python -I tmpl8_masks.py [root of sprites/pokemon/versions] -> out/tmpl8/assets/{masks.npz, variants_meta.json, species_variants.json}"""
import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl5_masks import sil, ROOT
A5 = os.path.join(ROOT, 'out', 'tmpl5', 'assets'); O = os.path.join(ROOT, 'out', 'tmpl8', 'assets'); os.makedirs(O, exist_ok=True)
VER = sys.argv[1] if len(sys.argv) > 1 else '/home/user/pokeapi/sprites/sprites/pokemon/versions'
SETS = [('v1rb', 'generation-i/red-blue/transparent', 151), ('v1ye', 'generation-i/yellow/transparent', 151),
        ('v2go', 'generation-ii/gold/transparent', 251), ('v2si', 'generation-ii/silver/transparent', 251),
        ('v2cr', 'generation-ii/crystal/transparent', 251)]

if __name__ == '__main__':
    M0 = np.load(os.path.join(A5, 'masks.npz'))['masks']; meta = json.load(open(os.path.join(A5, 'variants_meta.json')))['meta']
    spv = {int(k): v for k, v in json.load(open(os.path.join(A5, 'species_variants.json'))).items()}
    p = pd.read_csv(os.path.join(ROOT, 'data', 'pokeapi', 'pokemon.csv')); sp = dict(zip(p['id'], p['species_id']))
    new, nm = [], []
    for kind, sub, n in SETS:
        for back in (0, 1):
            for pid in range(1, n + 1):
                f = os.path.join(VER, sub, 'back' if back else '', f'{pid}.png')
                if not os.path.exists(f): continue
                m = sil(f)
                if m is None: continue
                new.append(m); nm.append(dict(kind=kind + ('b' if back else 'f'), pokemon_id=pid, species_id=int(sp[pid]), identifier=f'{kind}{"b" if back else "f"}-{pid}', is_default=0, file=f))
    M = np.concatenate([M0, np.stack(new)]); V0 = len(M0); keep = 0
    for k, x in enumerate(nm):
        v = V0 + k; old = spv.get(x['species_id'], [])
        dmin = min([np.abs(M[v].astype(np.float32) - M[o]).mean() for o in old] or [999])
        x['vid'] = v; x['dmin'] = float(dmin); meta.append(x)
        if dmin < 2.0: continue
        spv.setdefault(x['species_id'], []).append(v); keep += 1
    np.savez_compressed(os.path.join(O, 'masks.npz'), masks=M)
    json.dump(dict(meta=meta, size=96), open(os.path.join(O, 'variants_meta.json'), 'w'))
    json.dump({str(k): v for k, v in spv.items()}, open(os.path.join(O, 'species_variants.json'), 'w'))
    print('masks', M.shape, 'new', len(nm), 'kept', keep)
