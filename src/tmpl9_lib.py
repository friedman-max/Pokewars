"""tmpl9 helpers: mask variants added on top of tmpl8 (tmpl9_masks.py sources; assets dir A9, default out/tmpl9/assets).
  variants9() -> (cv_new, M): per class the variants in A9 species_variants NOT in the tmpl8 set (tmpl8 masks are a prefix of
                 the tmpl9 masks, so tmpl5/tmpl8 starts index M unchanged);
  vkind9()   -> kinds: tmpl5 0..6, tmpl8 version sprites 7 (front) / 8 (back), tmpl9 sets 9 (front) / 10 (back)."""
import os, json, numpy as np
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def a9(): return os.environ.get('A9', os.path.join(R, 'out', 'tmpl9', 'assets'))


def variants9(sets=None):
    """sets: optional comma list of tmpl9 set names to keep (e.g. 'sg_rg,sg_rb')."""
    A = os.path.join(R, 'out', 'provenance', 'assets'); A8 = os.path.join(R, 'out', 'tmpl8', 'assets')
    c2d = np.load(os.path.join(A, 'class_to_dex_checked.npy'))
    sp8 = {int(k): set(v) for k, v in json.load(open(os.path.join(A8, 'species_variants.json'))).items()}
    sp9 = {int(k): v for k, v in json.load(open(os.path.join(a9(), 'species_variants.json'))).items()}
    kind = {x['vid']: x['kind'] for x in json.load(open(os.path.join(a9(), 'variants_meta.json')))['meta']}
    ok = (lambda v: True) if not sets else (lambda v, s=set(sets.split(',')): kind[v][:-1] in s)
    cv = [[v for v in sp9.get(int(c2d[c]), []) if v not in sp8.get(int(c2d[c]), set()) and ok(v)] for c in range(1025)]
    return cv, np.load(os.path.join(a9(), 'masks.npz'))['masks']


def vkind9():
    m = json.load(open(os.path.join(a9(), 'variants_meta.json')))['meta']
    n8 = len(json.load(open(os.path.join(R, 'out', 'tmpl8', 'assets', 'variants_meta.json')))['meta'])
    ks = {'oa': 0, 'home': 1, 'fd': 2, 'bd': 3, 'oacf': 4, 'homecf': 5, 'homef': 6}
    k = np.zeros(len(m), np.int64)
    for x in m:
        b = 7 if x['vid'] < n8 else 9
        k[x['vid']] = ks.get(x['kind'], b + (0 if x['kind'].endswith('f') else 1))
    return k
