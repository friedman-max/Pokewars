"""t25: assemble out-of-fold per-species sim predictions (0-1, per labeled row, train.csv labeled order) from K fold fits.
python -I src/t25_oof.py --val 1 --pre out/t25/sv1 --full out/t25/pt_1e-6_lab.npy --out out/t25/oof_v1.npy
Fold assignment replicates t23_torch.py --fold: tr = perm[15000:] (val) or perm, fold = RandomState(7).permutation(len(tr)) % K.
Val rows (val mode) take the full-train-split fit; in full mode every row is OOF."""
import numpy as np, pandas as pd, argparse, os
ap = argparse.ArgumentParser(); ap.add_argument('--val', type=int, default=1); ap.add_argument('--pre'); ap.add_argument('--full', default='')
ap.add_argument('--K', type=int, default=5); ap.add_argument('--out'); g = ap.parse_args()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
y = pd.read_csv(os.path.join(ROOT, 'data', 'train.csv')).dropna(subset=['pokemon_id1']).result.values / 10
idx = np.random.RandomState(0).permutation(len(y)); va = idx[:15000]; tr = idx[15000:] if g.val else idx
fo = np.random.RandomState(7).permutation(len(tr)) % g.K
o = np.full(len(y), np.nan)
if g.full: o[:] = np.load(g.full)
for k in range(g.K):
    p = np.load(f'{g.pre}_f{k}_lab.npy'); s = tr[fo == k]; o[s] = p[s]
    print('fold', k, 'OOF rmse %.4f' % (np.sqrt(np.mean((p[s] - y[s]) ** 2)) * 10), 'in-fold-trained rows rmse %.4f' % (np.sqrt(np.mean((p[tr[fo != k]] - y[tr[fo != k]]) ** 2)) * 10))
assert not np.isnan(o).any()
r = lambda s: np.sqrt(np.mean((o[s] - y[s]) ** 2)) * 10
print('OOF rmse train rows %.4f' % r(tr), 'val rows %.4f' % r(va) if g.val else '')
np.save(g.out, o.astype(np.float32))
