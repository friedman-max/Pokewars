"""Held experiments for the held-vs-test temperature gap (pool2 recipe: loglin committee+cnn1,cnn2a,cnn2b with the
params of submissions/pool2_all4_T10.csv.pool2.npz; held-clean matrix out/mat2/fin_nh_ens_M.npy; soft mask ks 8).
  python tgap_held.py curves [--map p1|gap]   held RMSE vs T for each environment variant (a_s 0.5 as in pool2_submit)
  python tgap_held.py sweep  [--map p1|gap]   corrected-test analog: grid over a_s and T
Variants:
  base      : the held pipeline of eval_mat2_pool2.py (in-set exclusion over the 12k held rows only)
  +test     : additionally exclude the pairs of the 80k test battles (pooled raw test posteriors, same T, a_s);
              on test, every unlabeled-train battle (held included) is excluded through lu, so this is the held analog
  +testC    : same, test committee quantile-mapped to the HELD committee profile
  cmap      : held committee quantile-mapped to the TEST committee profile before pooling (simulates the test-side
              committee over-confidence on held)
  cmap+test : both  (= the held analog of the raw test pipeline; compare with the public curve)
Every number is printed as all (half0/half1) with rows 0::2 / 1::2."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import argparse, numpy as np
from pipeline import P, held, rmse, test_pairs
from pool2 import load_sources, combine
from tgap_lib import predict_soft_x, gap_map, p1_map

TAGS = ['cnn1', 'cnn2a', 'cnn2b']


def prm_load():
    z = np.load(P('submissions', 'pool2_all4_T10.csv.pool2.npz'), allow_pickle=True)
    return {k: z[k] for k in z.files if k not in ('tags', 'model')}


def comm_L(split):
    return load_sources([], split)[0][0][1]


def pooled(split, prm, ref_L=None, method='p1'):
    """Pooled (I, L); ref_L: committee log-probs whose confidence profile the committee is quantile-mapped onto."""
    S, _ = load_sources(TAGS, split)
    if ref_L is not None:
        I0, L0 = S[0]
        if method == 'p1': L0m, _ = p1_map(L0, ref_L)
        else: r = ref_L.astype(np.float64); L0m, _ = gap_map(L0, r[:, 0] - r[:, 1])
        S = [(I0, L0m)] + S[1:]
    return combine(S, 'loglin', prm)


def setup():
    pl, y, _ = held()
    M = np.load(P('out', 'mat2', 'fin_nh_ens_M.npy')).astype(np.float64)
    lu = np.load(P('out', 'mat2', 'pool2_held_cache.npz'))['lu']      # held-clean base mask + unlabeled log-weights
    return pl, y, M, lu, test_pairs()[0]


def run(M, lu, H, pl, y, T, a_s, ex, tp):
    p = predict_soft_x(M, lu, *H, pl, T, a_s, 8, extra=None if ex is None else (ex[0], ex[1], tp))
    h0, h1 = slice(0, None, 2), slice(1, None, 2)
    return rmse(p, y), rmse(p[h0], y[h0]), rmse(p[h1], y[h1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['curves', 'sweep'])
    ap.add_argument('--map', default='p1'); ap.add_argument('--Ts', default=None); ap.add_argument('--as', dest='a_s', default=None)
    g = ap.parse_args(); prm = prm_load(); pl, y, M, lu, tp = setup()
    Lh, Lt = comm_L('held'), comm_L('test')
    if g.mode == 'curves':
        Ts = [float(t) for t in (g.Ts or '0.8,1.0,1.2,1.5,1.8,2.2').split(',')]
        Hb, Tb = pooled('held', prm), pooled('test', prm)
        Hc, Tc = pooled('held', prm, Lt, g.map), pooled('test', prm, Lh, g.map)
        var = {'base': (Hb, None), '+test': (Hb, Tb), '+testC': (Hb, Tc), 'cmap': (Hc, None), 'cmap+test': (Hc, Tb)}
        for name, (H, ex) in var.items():
            r = [(T,) + run(M, lu, H, pl, y, T, 0.5, ex, tp) for T in Ts]
            print(f'{name:10s}', '  '.join(f'T{T}: {a:.4f} ({b:.4f}/{c:.4f})' for T, a, b, c in r), flush=True)
    else:
        Hb, Tc = pooled('held', prm), pooled('test', prm, Lh, g.map)
        for a_s in [float(a) for a in (g.a_s or '0.5,1.0,1.5,2.0').split(',')]:
            r = [(T,) + run(M, lu, Hb, pl, y, T, a_s, Tc, tp) for T in [float(t) for t in (g.Ts or '0.9,1.0,1.1,1.2').split(',')]]
            print(f'a_s {a_s:<4}', '  '.join(f'T{T}: {a:.4f} ({b:.4f}/{c:.4f})' for T, a, b, c in r), flush=True)
