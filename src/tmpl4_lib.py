"""tmpl4 helpers: per-(image, candidate) template features from the tmpl3 runs (out/tmpl3/<split>{,k16,k16b,x}_ll_*.npz)
merged per (image, class) by the best start of ll + lam*erase (the tmpl3 score), plus any tmpl4 runs (out/tmpl4/...).
  feats(split, lam=1.25, extra_dirs=()) -> dict image -> (classes (k,), F (k, nf)) with columns FCOLS."""
import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *

FCOLS = ['s', 'll', 'erase', 'sig', 'blur', 'ang', 'scale', 'eps', 'shear', 'tx', 'ty', 'vid']


def lsm(a): return a - np.logaddexp.reduce(a, -1, keepdims=True)


_KIND = None


def vkind():
    """(V,) int: 0 oa, 1 home, 2 fd (front sprite), 3 bd (back sprite) per mask variant id."""
    global _KIND
    if _KIND is None:
        import json
        m = json.load(open(os.path.join(A, 'variants_meta.json')))['meta']; ks = ['oa', 'home', 'fd', 'bd']
        _KIND = np.zeros(max(x['vid'] for x in m) + 1, np.int64)
        for x in m: _KIND[x['vid']] = ks.index(x['kind'])
    return _KIND


def _add(D, f, lam, vpen=None):
    z = np.load(f); s = z['ll'] + lam * z['erase']
    if vpen is not None: s = s - np.asarray(vpen, np.float32)[vkind()[z['S'][..., 0].astype(np.int64)]]
    b = s.argmax(2)[..., None]
    g = lambda k: np.take_along_axis(z[k], b, 2)[..., 0]
    F = np.stack([s.max(2), g('ll'), g('erase'), g('sig'), g('blur'), np.abs(g('ang')), g('scale'), g('eps'), g('shear'),
                  g('tx'), g('ty'), np.take_along_axis(z['S'][..., 0], b, 2)[..., 0]], -1).astype(np.float32)
    for i, im in enumerate(z['ix']):
        e = D.setdefault(int(im), {})
        for c, fr in zip(z['C'][i].tolist(), F[i]):
            if c not in e or fr[0] > e[c][0]: e[c] = fr


def feats(split, lam=1.25, dirs=(('tmpl3', ('', 'k16', 'k16b', 'x')),), vpen=None):
    """vpen: per-kind (oa, home, fd, bd) penalty subtracted from each start's score before the max over starts."""
    D = {}
    for dn, tags in dirs:
        for t in tags:
            for f in sorted(glob.glob(P('out', dn, f'{split}{t}_ll_[0-9][0-9][0-9].npz'))): _add(D, f, lam, vpen)
    return {im: (np.array(list(e.keys())), np.stack(list(e.values()))) for im, e in D.items()}


def rerank(Lrow, Irow, cands, add):
    """add (k,) template term for cands (subset of Irow); classes outside cands get add.min()."""
    a = np.full(len(Irow), add.min()); pos = {c: j for j, c in enumerate(Irow)}
    for c, v in zip(cands, add):
        if c in pos: a[pos[c]] = v
    return lsm(Lrow + a)
