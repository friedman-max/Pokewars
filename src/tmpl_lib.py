"""Shared helpers for the generative template-likelihood recognizer (tmpl_*.py).
Pooled posteriors of the current best tags (committee+cnn1,cnn2a,cnn3a,knn2b, tgap2 loglin pool, test p1-mapped)
are cached in out/tmpl/pooled.npz; sprite masks come from out/provenance/assets (PokeAPI sprites, user-approved)."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '2')
import json, numpy as np
from pipeline import P, held_names, test_pairs

TAGS = ['cnn1', 'cnn2a', 'cnn3a', 'knn2b']
OUT = P('out', 'tmpl'); os.makedirs(OUT, exist_ok=True)
A = P('out', 'provenance', 'assets')


def pooled():
    f = os.path.join(OUT, 'pooled.npz')
    if not os.path.exists(f):
        from pool2 import load_sources, combine
        from tgap2 import load_params, mapped_test
        hs, hn = load_sources(TAGS, 'held'); ts, tn = load_sources(TAGS, 'test')
        prm = load_params(TAGS); tsm, done = mapped_test(TAGS, hs, ts, 'auto', 0.03); print('mapped', done)
        It, Lt = combine(tsm, 'loglin', prm); Ih, Lh = combine(hs, 'loglin', prm)
        np.savez(f, Ih=Ih, Lh=Lh, It=It, Lt=Lt, hn=hn, tn=tn)
    z = np.load(f, allow_pickle=True); return {k: z[k] for k in z.files}


def images(names, split):
    X = np.load(P('data', 'images', f'{split}_u8.npy'), mmap_mode='r')
    nm = [l.strip() for l in open(P('data', 'images', f'{split}_names.txt'))]
    pos = {n: i for i, n in enumerate(nm)}
    idx = np.array([pos[os.path.basename(n)] for n in names])
    return np.asarray(X[np.sort(idx)])[np.argsort(np.argsort(idx))]


def truth_held(hn):
    ps = np.load(P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(ps['names'])}
    s = np.array([pos[n] for n in hn]); return ps['label'][s].astype(np.int64), ps['conf'][s]


def class_variants():
    """list over classes of variant-id lists, and masks (V,96,96) float32 in 0..1."""
    c2f = os.path.join(A, 'class_to_dex_checked.npy')
    c2d = np.load(c2f if os.path.exists(c2f) else P('data', 'class_to_dex.npy'))
    print('class_to_dex:', c2f if os.path.exists(c2f) else 'data/class_to_dex.npy')
    spv = {int(k): v for k, v in json.load(open(os.path.join(A, 'species_variants.json'))).items()}
    M = np.load(os.path.join(A, 'masks.npz'))['masks']
    return [spv[int(c2d[c])] for c in range(1025)], M
