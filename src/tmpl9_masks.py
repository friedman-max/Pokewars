"""tmpl9 mask set = tmpl8 masks (out/tmpl8/assets) + further PokeAPI sprite sources (sparse checkout /home/user/pokeapi/sprites):
Sugimori watercolor artwork (other/official-artwork/versions: gen-I red-and-green, red-and-blue; gen-II gold-and-silver), Showdown,
Gen V black-white (static back, animated first frame), Dream World (SVG via cairosvg), LGPE, X/Y, ORAS, USUM, SwSh, BDSP, PLA.
Same silhouette convention as tmpl5_masks.sil (alpha > .5 bbox, centered square, LANCZOS 96 px). Duplicates of a species'
existing silhouettes (mean abs diff < 2/255) are recorded in the meta but not added to species_variants.
  SETS=sg_rg,sg_rb,sg_gs python -I tmpl9_masks.py [--maxsp 251] [--out out/tmpl9/assets]
Kinds are '<set>f' / '<set>b' (front / back)."""
import os, sys, io, json, argparse, numpy as np, pandas as pd
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl5_masks import ROOT, S
SPR = '/home/user/pokeapi/sprites/sprites/pokemon'
A8 = os.path.join(ROOT, 'out', 'tmpl8', 'assets')
# set -> (front dir, back dir or None, extensions)
SRC = {
    'sg_rg': ('other/official-artwork/versions/generation-i/red-and-green', None, ('png',)),
    'sg_rb': ('other/official-artwork/versions/generation-i/red-and-blue', None, ('png',)),
    'sg_gs': ('other/official-artwork/versions/generation-ii/gold-and-silver', None, ('png',)),
    'sd': ('other/showdown', 'other/showdown/back', ('gif',)),
    'sdf': ('other/showdown/female', None, ('gif',)),
    'bwa': ('versions/generation-v/black-white/animated', 'versions/generation-v/black-white/animated/back', ('gif',)),
    'bw': (None, 'versions/generation-v/black-white/back', ('png',)),
    'bwfe': ('versions/generation-v/black-white/female', None, ('png',)),
    'dw': ('other/dream-world', None, ('svg',)),
    'lg': ('versions/generation-vii/lets-go-pikachu-lets-go-eevee', 'versions/generation-vii/lets-go-pikachu-lets-go-eevee/back', ('gif', 'png', 'webp')),
    'xy': ('versions/generation-vi/x-y', 'versions/generation-vi/x-y/back', ('png',)),
    'or': ('versions/generation-vi/omega-ruby-alpha-sapphire', 'versions/generation-vi/omega-ruby-alpha-sapphire/back', ('png',)),
    'us': ('versions/generation-vii/ultra-sun-ultra-moon', 'versions/generation-vii/ultra-sun-ultra-moon/back', ('gif', 'png', 'webp')),
    'ss': ('versions/generation-viii/sword-shield', 'versions/generation-viii/sword-shield/back', ('webp', 'png', 'gif')),
    'bd': ('versions/generation-viii/brilliant-diamond-shining-pearl', 'versions/generation-viii/brilliant-diamond-shining-pearl/back', ('webp', 'png', 'gif')),
    'la': ('versions/generation-viii/legends-arceus', None, ('webp', 'png', 'gif')),
    'pf': ('female', 'back/female', ('png',)),
    'cra': ('versions/generation-ii/crystal/animated', 'versions/generation-ii/crystal/animated/back', ('gif', 'png')),
    'ema': ('versions/generation-iii/emerald/animated', None, ('png', 'gif')),
}


def alpha(path):
    """first frame alpha in 0..1 (GIF/WebP: frame 0; SVG rendered at 512 px)."""
    if path.endswith('.svg'):
        import cairosvg
        im = Image.open(io.BytesIO(cairosvg.svg2png(url=path, output_width=512)))
    else:
        im = Image.open(path)
        if im.size[0] > 2000 or im.size[1] > 2000: return None
        im.seek(0)
    return np.array(im.convert('RGBA'))[..., 3].astype(np.float32) / 255


def sil_a(a):
    ys, xs = np.where(a > 0.5)
    if len(ys) < 20: return None
    a = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = a.shape; L = max(h, w)
    c = np.zeros((L, L), np.float32); c[(L - h) // 2:(L - h) // 2 + h, (L - w) // 2:(L - w) // 2 + w] = a
    return np.array(Image.fromarray((c * 255).astype(np.uint8)).resize((S, S), Image.LANCZOS))


def find(d, pid, exts):
    for e in exts:
        f = os.path.join(SPR, d, f'{pid}.{e}')
        if os.path.exists(f): return f
    return None


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--maxsp', type=int, default=251); ap.add_argument('--out', default=os.path.join(ROOT, 'out', 'tmpl9', 'assets'))
    ap.add_argument('--base', default=A8); ap.add_argument('--sets', default=os.environ.get('SETS', ','.join(SRC)))
    g = ap.parse_args(); os.makedirs(g.out, exist_ok=True)
    M0 = np.load(os.path.join(g.base, 'masks.npz'))['masks']; meta = json.load(open(os.path.join(g.base, 'variants_meta.json')))['meta']
    spv = {int(k): v for k, v in json.load(open(os.path.join(g.base, 'species_variants.json'))).items()}
    p = pd.read_csv(os.path.join(ROOT, 'data', 'pokeapi', 'pokemon.csv')); sp = dict(zip(p['id'], p['species_id']))
    new, nm = [], []
    for kind in g.sets.split(','):
        fd, bd, exts = SRC[kind]
        for back, d in ((0, fd), (1, bd)):
            if d is None: continue
            nf = 0
            for pid in range(1, g.maxsp + 1):
                f = find(d, pid, exts)
                if f is None: continue
                try: a = alpha(f)
                except Exception as e: print('bad', f, e); continue
                m = None if a is None else sil_a(a)
                if m is None: continue
                new.append(m); nf += 1
                nm.append(dict(kind=kind + ('b' if back else 'f'), pokemon_id=pid, species_id=int(sp[pid]), identifier=f'{kind}{"b" if back else "f"}-{pid}', is_default=0, file=f))
            print(kind, 'back' if back else 'front', nf, flush=True)
    M = np.concatenate([M0, np.stack(new)]); V0 = len(M0); keep = {}
    for k, x in enumerate(nm):
        v = V0 + k; old = spv.get(x['species_id'], [])
        dmin = min([np.abs(M[v].astype(np.float32) - M[o]).mean() for o in old] or [999])
        x['vid'] = v; x['dmin'] = float(dmin); meta.append(x)
        if dmin < 2.0: continue
        spv.setdefault(x['species_id'], []).append(v); keep[x['kind']] = keep.get(x['kind'], 0) + 1
    np.savez_compressed(os.path.join(g.out, 'masks.npz'), masks=M)
    json.dump(dict(meta=meta, size=S), open(os.path.join(g.out, 'variants_meta.json'), 'w'))
    json.dump({str(k): v for k, v in spv.items()}, open(os.path.join(g.out, 'species_variants.json'), 'w'))
    print('masks', M.shape, 'new', len(nm), 'kept', keep)
