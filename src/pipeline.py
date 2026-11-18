"""Low-memory end-to-end pipeline.
pred(row) = sum_{i<j, (i,j) unseen in labeled train} q1_i q2_j M_ij / normalizer,
with q = softmax(logp / T) restricted to each image's top-k classes.
"""
import os, numpy as np, pandas as pd
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
P = lambda *a: os.path.join(ROOT, *a)
N = 1025

def known_mask(pseudo=None, conf=0.99, drop_rows=None):
    """Allowed pairs: i<j and not already seen in train. Class pairs never repeat anywhere in train
    (unlabeled battles included), so with `pseudo` (npz from pseudo.py) the confidently pseudo-labeled
    pairs of unlabeled battles are excluded too. `drop_rows`: train row indices to skip (held eval)."""
    tr = pd.read_csv(P('data', 'train.csv'), usecols=['noisy_image1', 'noisy_image2', 'pokemon_id1', 'pokemon_id2'])
    lab = tr.dropna(subset=['pokemon_id1'])
    a = lab.pokemon_id1.values.astype(int) - 1; b = lab.pokemon_id2.values.astype(int) - 1
    m = np.triu(np.ones((N, N), bool), 1); m[a, b] = False
    if pseudo is not None:
        z = np.load(pseudo, allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
        u = tr[tr.pokemon_id1.isna()]
        if drop_rows is not None: u = u.drop(index=drop_rows)
        ia = np.array([pos[x] for x in u.noisy_image1]); ib = np.array([pos[x] for x in u.noisy_image2])
        ok = np.minimum(z['conf'][ia], z['conf'][ib]) > conf
        m[z['label'][ia][ok], z['label'][ib][ok]] = False
    return m

def load_topk(path):
    z = np.load(path); return z['idx'].astype(np.int64), z['logp'].astype(np.float32)

def test_pairs():
    te = pd.read_csv(P('data', 'test.csv'), usecols=['noisy_image1', 'noisy_image2'])
    names = np.array(sorted(pd.unique(pd.concat([te.noisy_image1, te.noisy_image2]))))
    pos = {n: i for i, n in enumerate(names)}
    return np.c_[[pos[x] for x in te.noisy_image1], [pos[x] for x in te.noisy_image2]], names

def held():
    h = np.load(P('probs', 'held_index.npz'), allow_pickle=True)
    return h['pair_local'], h['truth'], h['rows']

def held_names():
    pl, _, rows = held()
    tr = pd.read_csv(P('data', 'train.csv'), usecols=['noisy_image1', 'noisy_image2'])
    names = np.empty(pl.max() + 1, object)
    names[pl[:, 0]] = tr.noisy_image1.values[rows]; names[pl[:, 1]] = tr.noisy_image2.values[rows]
    return names

def pool(sources, weights, k=32):
    """Log-linear pooling of several top-k sources (missing classes get the source's min logp)."""
    n = sources[0][0].shape[0]; I = np.zeros((n, k), np.int64); L = np.zeros((n, k), np.float32)
    for r in range(n):
        cand = np.unique(np.concatenate([s[0][r] for s in sources]))
        tot = np.zeros(len(cand), np.float32)
        for (si, sl), w in zip(sources, weights):
            d = dict(zip(si[r], sl[r])); fl = sl[r].min()
            tot += w * np.array([d.get(c, fl) for c in cand], np.float32)
        o = np.argsort(-tot)[:k]; I[r, :len(o)] = cand[o]; L[r, :len(o)] = tot[o]; L[r, len(o):] = -1e9
    return I, L

def predict(M, mask, I, L, pairs, T=0.7, chunk=4000):
    Mm = np.where(mask, M, 0).astype(np.float32); W = mask.astype(np.float32)
    out = np.zeros(len(pairs))
    for s in range(0, len(pairs), chunk):
        a, b = pairs[s:s+chunk, 0], pairs[s:s+chunk, 1]
        i1, i2 = I[a], I[b]
        q1 = np.exp((L[a] - L[a].max(1, keepdims=True)) / T); q1 /= q1.sum(1, keepdims=True)
        q2 = np.exp((L[b] - L[b].max(1, keepdims=True)) / T); q2 /= q2.sum(1, keepdims=True)
        sub = Mm[i1[:, :, None], i2[:, None, :]]; w = W[i1[:, :, None], i2[:, None, :]]
        num = np.einsum('ni,nij,nj->n', q1, sub, q2); den = np.einsum('ni,nij,nj->n', q1, w, q2)
        out[s:s+chunk] = num / np.maximum(den, 1e-30)
    return np.clip(out, 0, 10)

rmse = lambda p, y: float(np.sqrt(np.mean((p - y) ** 2)))

def predict_excl(M, mask, I, L, pairs, T=0.7, conf=0.99):
    """Pairs never repeat, so confidently identified pairs of OTHER rows in the same set are excluded too.
    Rows that are themselves confident keep the plain mask (their own pair must stay allowed)."""
    c = np.exp(L[:, 0]); a, b = pairs[:, 0], pairs[:, 1]
    sure = (c[a] > conf) & (c[b] > conf) & (I[a, 0] < I[b, 0])
    m2 = mask.copy(); m2[I[a[sure], 0], I[b[sure], 0]] = False
    out = predict(M, m2, I, L, pairs, T)
    out[sure] = predict(M, mask, I, L, pairs[sure], T)
    return out, int(sure.sum())
