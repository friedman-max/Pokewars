"""fit labeled images of a class pair to the UNION of both classes' tmpl9 variants (truth-blind within pair), save pose + aligned canonical image."""
import os, sys, time, json
sys.path.insert(0, '/home/user/Pokewars/src')
import numpy as np, pandas as pd, torch, torch.nn.functional as F
import tgpu_lib as G
from tmpl8_lib import refine8
from tmpl8_run import CFG as C8
import tmpl12_cal as tc
R = '/home/user/Pokewars/'
a, b = int(sys.argv[1]), int(sys.argv[2]); nmax = int(sys.argv[3]) if len(sys.argv) > 3 else 999; NS = 6
MM = np.load(R + 'out/tmpl9/assets/masks.npz')['masks']
var = sorted(set(tc.SP9[int(tc.C2D[a])]) | set(tc.SP9[int(tc.C2D[b])]))
lab = pd.read_pickle('lab.pkl'); sel = lab[lab.c.isin([a, b])].groupby('c').head(nmax)
Xa = np.load(R + 'data/images/train_u8.npy', mmap_mode='r'); idx = sel.i.values.astype(int)
X = np.stack([np.asarray(Xa[i]) for i in idx]); y = (sel.c.values == b).astype(int)
t0 = time.time()
co = G.Coarse('cpu'); rho, S = co(G.prep(X), np.c_[np.arange(len(X)), np.zeros(len(X), int)], [var], torch.tensor(MM), R=NS)
S = S.reshape(-1, 6); img = np.repeat(np.arange(len(X)), NS); print('coarse', time.time() - t0, flush=True)
ll, PAR, MU = refine8(X, img, S, MM, ret_mu=True, **C8['p2']); sc = ll + 1.2 * PAR['erase']
best = np.array([np.argmax(sc[img == k]) + k * NS for k in range(len(X))]); print('refine', time.time() - t0, flush=True)
P_ = {k: v[best] for k, v in PAR.items()}; Sb = S[best]; MUb = MU[best]
# canonical sampling: p = A u + t
fl = Sb[:, 1]; s = P_['scale']; an = P_['aniso']; ang = np.deg2rad(P_['ang']); shr = P_['shear']
c, sn = np.cos(ang), np.sin(ang); sx, sy = s * an * fl, s / an
A = np.stack([np.stack([c * sx, c * shr * sy - sn * sy, P_['tx'] * 2 / 32], 1), np.stack([sn * sx, sn * shr * sy + c * sy, P_['ty'] * 2 / 32], 1)], 1)
grid = F.affine_grid(torch.tensor(A, dtype=torch.float32), (len(X), 1, 48, 48), align_corners=False)
x = torch.tensor(X, dtype=torch.float32); sp = ((x == 25) | (x == 245)).float()
z = (x - torch.tensor(P_['bg'])[:, None, None]) / torch.tensor(P_['fg'] - P_['bg'])[:, None, None]
r = (x - torch.tensor(MUb)) / torch.tensor(P_['sig'])[:, None, None]
def samp(t): return F.grid_sample(t[:, None], grid, align_corners=False, padding_mode='zeros')[:, 0].numpy()
ok = samp(1 - sp); Z = samp(z * (1 - sp)); Rr = samp(r * (1 - sp)); Mu = samp((torch.tensor(MUb) - torch.tensor(P_['bg'])[:, None, None]) / torch.tensor(P_['fg'] - P_['bg'])[:, None, None])
np.savez_compressed(f'lab_{a}_{b}.npz', y=y, idx=idx, X=X, MU=MUb, S=Sb, Z=Z, R=Rr, OK=ok, MUc=Mu, **{'p_' + k: v for k, v in P_.items()}, sc=sc[best])
print('done', time.time() - t0, flush=True)
