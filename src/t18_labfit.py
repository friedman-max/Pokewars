"""t18: fit labeled (non-held) train images to their TRUE class with a WIDE pose box, to see whether the standard search box
(|ang| <= 90 (+-95 hard), scale 0.62..1.45, blur 0.25..1.6, |t| <= 9, shear sd 0.15) cuts off the generator's distribution.
Coarse: +-180 deg / 6, scales 0.45..2.0 (16), all variants of the class, top R starts; refine_t cfg (a2 or p2) with the wide box
(degmax 400 = no angle penalty, smin 0.4, smax 2.2, bmin 0.05, bmax 3.0, tmax 14, shw 0.4).
  python -I t18_labfit.py --per 4 --cfg a2 --part 0 --nparts 4 -> out/t18/labfit_<cfg>_<part>.npz"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, torch
import tgpu_lib as G
from pipeline import P
import tmpl12_cal as tc

WIDEB = dict(degmax=400, deghard=500, smin=0.4, smax=2.2, bmin=0.05, bmax=3.0, tmax=14, shw=0.4)


def lab_table():
    names = [l.strip() for l in open(P('data', 'images', 'train_names.txt'))]; pos = {n: i for i, n in enumerate(names)}
    tr = pd.read_csv(P('data', 'train.csv')); lab = tr.dropna(subset=['pokemon_id1'])
    L = pd.concat([pd.DataFrame({'n': lab.noisy_image1, 'c': lab.pokemon_id1}), pd.DataFrame({'n': lab.noisy_image2, 'c': lab.pokemon_id2})]).drop_duplicates('n')
    hn = set(os.path.basename(n) for n in np.load(P('out', 't13', 'cache_tmpl14.npz'), allow_pickle=True)['hn'])
    L['b'] = L.n.str.replace('images/train/', ''); L = L[~L.b.isin(hn)]
    L['i'] = L.b.map(pos); L['c'] = L.c.astype(int) - 1; return L[['i', 'c']].reset_index(drop=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--per', type=int, default=4); ap.add_argument('--cfg', default='a2')
    ap.add_argument('--R', type=int, default=6); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--nt', type=int, default=1)
    g = ap.parse_args(); torch.set_num_threads(g.nt)
    G.ANG = np.arange(-180, 180, 6.0); G.SC = 0.45 * (2.0 / 0.45) ** (np.arange(16) / 15)
    G.POSES = [(fl, a, s) for fl in (1.0, -1.0) for a in G.ANG for s in G.SC]
    L = lab_table(); sel = L.sample(frac=1, random_state=18).groupby('c').head(g.per).sort_values(['c', 'i']).reset_index(drop=True)
    sel = sel[sel.c % g.nparts == g.part].reset_index(drop=True); print('images', len(sel), flush=True)
    Xa = np.load(P('data', 'images', 'train_u8.npy'), mmap_mode='r'); X = np.stack([np.asarray(Xa[i]) for i in sel.i.values])
    MM = np.load(P('out', 'tmpl9', 'assets', 'masks.npz'))['masks']; Mt = torch.tensor(MM)
    cls_var = {c: list(tc.SP9[int(tc.C2D[c])]) for c in range(1025)}
    t0 = time.time(); co = G.Coarse('cpu')
    rho, S = co(G.prep(X), np.c_[np.arange(len(X)), sel.c.values], cls_var, Mt, R=g.R); print('coarse', time.time() - t0, flush=True)
    S = S.reshape(-1, 6); img = np.repeat(np.arange(len(X)), g.R)
    ll, PAR = G.refine_t(X, img, S, Mt, 'cpu', chunk=512, **dict(G.CFG[g.cfg], **WIDEB),
                         log=lambda a, b: print('refine', a, b, int(time.time() - t0), flush=True))
    sc = (ll + 1.2 * PAR['erase']).reshape(-1, g.R); b = sc.argmax(1) + np.arange(len(X)) * g.R
    os.makedirs(P('out', 't18'), exist_ok=True)
    np.savez(P('out', 't18', f'labfit_{g.cfg}_{g.part}.npz'), i=sel.i.values, c=sel.c.values, v=S[b, 0].astype(np.int32), flip=S[b, 1],
             sc=sc.max(1), ll=ll[b], **{k: v[b] for k, v in PAR.items()})
    print('LABFIT_DONE', time.time() - t0, flush=True)
