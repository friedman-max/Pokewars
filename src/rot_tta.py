"""Rotation-TTA check for the cnn4a weights on CPU (cheap, a few thousand images).
Uses the CNN val split (7 labeled images per class, RandomState(0) - identical to cnn2a..cnn7a, never trained on),
subsampled to --n images. Reports val top-1 accuracy for TTA view sets with and without +-60/+-90 rotations.
TTA ops (noise-filled affine warp, exact rot90) are imported from kaggle/cnn7a/kernel.py.
  python -I src/rot_tta.py [--w out/cnn4a/net.pt] [--n 2000] [--threads 4]"""
import os, sys, time, argparse, importlib.util, numpy as np, pandas as pd, torch

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
spec = importlib.util.spec_from_file_location('k7', REPO + '/kaggle/cnn7a/kernel.py'); K = importlib.util.module_from_spec(spec); spec.loader.exec_module(K)

ap = argparse.ArgumentParser(); ap.add_argument('--w', default=REPO + '/out/cnn4a/net.pt'); ap.add_argument('--n', type=int, default=2000)
ap.add_argument('--threads', type=int, default=4); a = ap.parse_args()
torch.set_num_threads(a.threads); t0 = time.time()

tr = pd.read_csv(REPO + '/data/train.csv'); lab = tr.dropna(subset=['pokemon_id1'])
im = pd.concat([lab[['noisy_image1', 'pokemon_id1']].set_axis(['i', 'c'], axis=1), lab[['noisy_image2', 'pokemon_id2']].set_axis(['i', 'c'], axis=1)]).drop_duplicates('i').reset_index(drop=True)
yL = im.c.values.astype(int) - 1
rng = np.random.RandomState(0); va = np.concatenate([rng.permutation(np.where(yL == c)[0])[:7] for c in range(1025)])
va = np.sort(np.random.RandomState(1).choice(va, min(a.n, len(va)), replace=False))
A = np.load(REPO + '/data/images/train_u8.npy', mmap_mode='r'); nm = open(REPO + '/data/images/train_names.txt').read().split()
pos = {n: i for i, n in enumerate(nm)}
X = np.stack([A[pos[os.path.basename(p)]] for p in im.i.values[va]]); y = yL[va]

net = K.WRN(16, 8); net.load_state_dict(torch.load(a.w, map_location='cpu')); net = net.to(memory_format=torch.channels_last)
POOL = [(0, 1), (30, 1), (-30, 1), (60, 1), (-60, 1), (90, 1), (-90, 1)]
K.POOL = POOL
PV = K.predict(net, X, 'cpu', POOL, bs=256, per_view=True)
print(f'{len(y)} val images, {a.w}, {time.time() - t0:.0f}s', flush=True)
print('single view (+flip) acc:', ' '.join(f'{v[0]}:{(PV[j].argmax(1) == y).mean():.4f}' for j, v in enumerate(POOL)))
R = K._R
for sn, vs in [('0', R(0)), ('0,+-30', R(0, 30)), ('0,+-30,+-60', R(0, 30, 60)), ('0,+-60', R(0, 60)), ('0,+-90', R(0, 90)),
               ('0,+-60,+-90', R(0, 60, 90)), ('0,+-30,+-60,+-90', R(0, 30, 60, 90))]:
    lp = K.combine(PV, vs); print(f'  TTA {sn:18s} acc {(lp.argmax(1) == y).mean():.4f}  nll {-lp[np.arange(len(y)), y].mean():.4f}')
print('done', round(time.time() - t0), 's')
