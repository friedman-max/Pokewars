"""Posterior-predictive check of the template score on held in-scope images.
For each selected image: fit truth t and rival w on the real image (gap_real = s_t - s_w), then regenerate a synthetic image
from the truth fit (gen_model forward model with the fitted pose/blur/levels/sigma, gen_model random erasing, S&P 1.5%)
and score the same pair (gap_syn). If the template model were right, gap_real ~ gap_syn in distribution.
  NT=2 python tmpl5_ppc.py --part 0 --nparts 2  -> out/tmpl5/ppc_<part>.npz"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl5_diag import *
import gen_model as gm

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--nctl', type=int, default=300); ap.add_argument('--tag', default='')
    g = ap.parse_args()
    R = np.load(os.path.join(O5, 'diag_rows.npy'))
    tw = np.where((R[:, 3] != R[:, 1]) & ~np.isnan(R[:, 4]))[0]
    d = pooled(); Fd = feats('held', 0.9, dirs=(('tmpl3', ('', 'k16', 'k16b', 'x')), ('tmpl4', ('y',))), vpen=[0, 0, 2, 2])
    ctl = np.where(R[:, 3] == R[:, 1])[0]; ctl = np.random.default_rng(0).choice(ctl, g.nctl, replace=False)
    rows = []
    for j in tw: rows.append((j, int(R[j, 1]), int(R[j, 3]), 1))
    for j in ctl:
        c, Fm = Fd[int(R[j, 0])]; o = np.argsort(-Fm[:, 0]); rows.append((j, int(R[j, 1]), int(c[o[1]]), 0))
    rows = np.array(rows)[g.part::g.nparts]
    cv, M = class_variants(); ims = R[rows[:, 0], 0].astype(int); X = images(d['hn'][ims], 'train'); n = len(rows)
    pairs = np.r_[np.c_[np.arange(n), rows[:, 1]], np.c_[np.arange(n), rows[:, 2]]]
    s, par, mu = fit_pairs(X, pairs, cv, M); gap_r = s[:n] - s[n:]
    print('real fitted', flush=True)
    rng = np.random.default_rng(1 + g.part)
    P = dict(fl=par['fl'][:n], ang=par['ang'][:n], scale=par['scale'][:n], aniso=par['aniso'][:n], shear=par['shear'][:n],
             tx=par['tx'][:n], ty=par['ty'][:n], blur=np.clip(par['blur'][:n], 0.3, 2), sigma=par['sig'][:n], bg=par['bg'][:n], fg=par['fg'][:n],
             sp=np.full(n, 0.015))
    Y, _ = gm.gen(M.astype(np.float32) / 255, par['vid'][:n], rng, P=P)
    s2, par2, _ = fit_pairs(Y, pairs, cv, M); gap_s = s2[:n] - s2[n:]
    np.savez(os.path.join(O5, f'ppc{g.tag}_{g.part}.npz'), rows=rows, gap_r=gap_r, gap_s=gap_s, s=s, s2=s2, Y=Y, X=X,
             **{'r_' + k: v for k, v in par.items()}, **{'s_' + k: v for k, v in par2.items()})
    print('done', flush=True)
