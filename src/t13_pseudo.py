"""t13 (v4) pseudo-labels: copy of pseudo3.py with two additions:
  --hprior TAGS  held images get the tgap2 pooled prior committee+TAGS (e.g. tmpl12; image-only evidence -> held-clean)
  --bal R        class-count balancing: the unlabeled pool has exactly 67 images/class; each BP round adds a
                 per-class log-bias step R*log(67/expected count) to the prior.
Original docstring follows.
v3 pseudo-labels for unlabeled-TRAIN images (successor of pseudo.py / softpseudo.py).

Differences from softpseudo.py:
  * prior = pool2 log-linear pool of CNN tags (default cnn1,cnn2a,cnn2b), weights fit by NLL on HELD images against
    the committee's confident top-1 (committee never sees battle results, so no held-result leak);
    in --mode full, held images use the committee+CNN pool2 params (submissions/pool2_all4_T10.csv.pool2.npz) instead
    (--committee 0 disables that, for the proxy-accuracy check).
  * likelihood N(result; M_ij, sigma) can be made robust: --lik t (Student-t, --nu) or --lik mix (eps * Uniform(0,10)).
  * proper loopy belief propagation (cavity messages, --cavity 1) with damping and more rounds.
Modes: --mode noheld drops held rows (leak-free, use with the held-clean matrix out/mat2/fin_nh_ens_M.npy);
       --mode full keeps every unlabeled row (for test, with models/matrix_ens_ps2.npy).
Output npz (same format as softpseudo.py): names, idx (n,32) int16, prob (n,32) float32, label, conf.
Usage: python pseudo3.py --mode noheld --matrix ../out/mat2/fin_nh_ens_M.npy --out ../out/pseudo3/v3_noheld_top.npz
"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '1')
import sys, argparse, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pipeline import P, N, load_topk, held, held_names
from softmask import base_mask
from pool2 import load_sources, union, label_col, fit_stack, combine, fmt

ap = argparse.ArgumentParser()
ap.add_argument('--mode', default='noheld', choices=['noheld', 'full'])
ap.add_argument('--matrix', default=None, help='default: fin_nh_ens_M (noheld) / models/matrix_ens_ps2.npy (full)')
ap.add_argument('--tags', default='cnn1,cnn2a,cnn2b'); ap.add_argument('--committee', type=int, default=1)
ap.add_argument('--T', type=float, default=1.0, help='prior temperature')
ap.add_argument('--lik', default='gauss', choices=['gauss', 't', 'mix'])
ap.add_argument('--sigma', type=float, default=0.25); ap.add_argument('--nu', type=float, default=3.0)
ap.add_argument('--eps', type=float, default=0.02)
ap.add_argument('--rounds', type=int, default=6); ap.add_argument('--damp', type=float, default=0.3)
ap.add_argument('--cavity', type=int, default=1)
ap.add_argument('--hprior', default=''); ap.add_argument('--hT', type=float, default=1.0, help='temperature of the --hprior prior'); ap.add_argument('--bal', type=float, default=0.0)
ap.add_argument('--hprob', default='', help='t19: held images take probs/<TAG>_unl_top32.npz (e.g. tmpl18d) as prior at temperature --hT')
ap.add_argument('--out', default=None); ap.add_argument('--quiet', type=int, default=0)
g = ap.parse_args()
if g.matrix is None: g.matrix = P('out', 'mat2', 'fin_nh_ens_M.npy') if g.mode == 'noheld' else P('models', 'matrix_ens_ps2.npy')
os.makedirs(P('out', 'pseudo3'), exist_ok=True)
tags = [t for t in g.tags.split(',') if t]

names = pd.read_csv(P('probs', 'cnn1_unl_names.csv')).iloc[:, 0].values
pos = {n: i for i, n in enumerate(names)}
hn = held_names(); hsel = np.array([pos[n] for n in hn])

# ---------------------------------------------------------------- prior
def tag_unl(t):
    I_, L_ = load_topk(P('probs', f'{t}_unl_top32.npz')); nm = pd.read_csv(P('probs', f'{t}_unl_names.csv')).iloc[:, 0].values
    d = {n: i for i, n in enumerate(nm)}; o = np.array([d[x] for x in names]); return I_[o], L_[o]

prior_cache = P('out', 'pseudo3', f'prior_{"_".join(tags)}.npz')
if os.path.exists(prior_cache):
    z = np.load(prior_cache, allow_pickle=True); I, L = z['I'], z['L']; prm = {k: z[k] for k in ('w', 'delta')}
else:
    hs, _ = load_sources(tags, 'held')                    # [committee, tags...] on held images
    CI, CL = hs[0]; ok = np.exp(CL[:, 0]) > 0.9            # committee-confident held images = fitting labels
    cand, F, miss, dup = union(hs[1:]); col = label_col(cand, dup, CI[:, 0]); ok &= col >= 0
    prm = fit_stack(F, miss, dup, col, ok, 'loglin', l2=1e-3)
    I, L = combine([tag_unl(t) for t in tags], 'loglin', prm)
    np.savez(prior_cache, I=I, L=L, **prm)
if not g.quiet: print('CNN prior pool', tags, fmt(prm), flush=True)
I = I.copy(); L = L.copy()
if g.mode == 'full' and g.committee:
    z = np.load(P('submissions', 'pool2_all4_T10.csv.pool2.npz'), allow_pickle=True)
    assert list(z['tags']) == ['cnn1', 'cnn2a', 'cnn2b']
    hs, _ = load_sources(['cnn1', 'cnn2a', 'cnn2b'], 'held')
    HI, HL = combine(hs, 'loglin', {'w': z['w'], 'delta': z['delta']}); I[hsel], L[hsel] = HI, HL
if g.hprior:
    from tgap2 import load_params
    ht = g.hprior.split(','); hs, _ = load_sources(ht, 'held')
    HI, HL = combine(hs, 'loglin', load_params(ht)); I[hsel], L[hsel] = HI[:, :I.shape[1]], HL[:, :I.shape[1]] * (g.T / g.hT)
    print('held prior from committee +', ht, flush=True)

if g.hprob:
    zh = np.load(P('probs', f'{g.hprob}_unl_top32.npz')); nh_ = pd.read_csv(P('probs', f'{g.hprob}_unl_names.csv')).iloc[:, 0].values
    assert (nh_ == hn).all(); k_ = I.shape[1]
    I[hsel], L[hsel] = zh['idx'][:, :k_].astype(I.dtype), zh['logp'][:, :k_].astype(L.dtype) * (g.T / g.hT)
    print('held prior from', g.hprob, flush=True)

# ---------------------------------------------------------------- battles + likelihood
tr = pd.read_csv(P('data', 'train.csv'), usecols=['noisy_image1', 'noisy_image2', 'pokemon_id1', 'result'])
u = tr[tr.pokemon_id1.isna()]
if g.mode == 'noheld': u = u.drop(index=held()[2])
a = np.array([pos[x] for x in u.noisy_image1]); b = np.array([pos[x] for x in u.noisy_image2]); y = u.result.values
M = np.load(g.matrix).astype(np.float32); W = base_mask().astype(np.float32)

def lik_fn(r):
    if g.lik == 'gauss': return np.exp(-r ** 2 / (2 * g.sigma ** 2))
    if g.lik == 't': return (1 + r ** 2 / (g.nu * g.sigma ** 2)) ** (-(g.nu + 1) / 2)
    return (1 - g.eps) * np.exp(-r ** 2 / (2 * g.sigma ** 2)) / (g.sigma * np.sqrt(2 * np.pi)) + g.eps / 10.0

K = I.shape[1]; LK = np.empty((len(a), K, K), np.float32)
for s in range(0, len(a), 5000):
    sl = slice(s, s + 5000); i1, i2 = I[a[sl]], I[b[sl]]
    LK[sl] = W[i1[:, :, None], i2[:, None, :]] * lik_fn(y[sl, None, None] - M[i1[:, :, None], i2[:, None, :]]) + 1e-30

# ---------------------------------------------------------------- loopy BP
lp_prior = (L - L.max(1, keepdims=True)) / g.T
def norm(lq): lq = lq - lq.max(1, keepdims=True); q = np.exp(lq); return q / q.sum(1, keepdims=True)
m1 = np.zeros((len(a), K)); m2 = np.zeros((len(a), K))   # log messages row -> image a / image b
acc = lp_prior.copy(); bias = np.zeros(N); lp0 = lp_prior.copy()
for rnd in range(g.rounds):
    qa = norm(acc[a] - m1) if g.cavity else norm(acc[a]); qb = norm(acc[b] - m2) if g.cavity else norm(acc[b])
    n1 = np.log(np.einsum('nij,nj->ni', LK, qb) + 1e-300); n2 = np.log(np.einsum('nij,ni->nj', LK, qa) + 1e-300)
    n1 -= n1.max(1, keepdims=True); n2 -= n2.max(1, keepdims=True)
    d = g.damp if rnd else 0.0
    m1 = d * m1 + (1 - d) * n1; m2 = d * m2 + (1 - d) * n2
    if g.bal and rnd:
        cnt = np.zeros(N); np.add.at(cnt, I.ravel(), norm(acc).ravel())
        bias += g.bal * np.log(67.0 / np.maximum(cnt, 1.0)); lp_prior = lp0 + bias[I]
        if not g.quiet: print(f'  count std before bias step {cnt.std():.3f}', flush=True)
    new = lp_prior.copy(); np.add.at(new, a, m1); np.add.at(new, b, m2)
    if not g.quiet:
        ch = float((norm(new).argmax(1) != norm(acc).argmax(1)).mean()) if rnd else float('nan')
        print(f'round {rnd}: argmax changed {ch:.5f}', flush=True)
    acc = new
belief = norm(acc)

# ---------------------------------------------------------------- proxy accuracy vs committee on held images
CI, CL = load_topk(P('probs', 'committee_held_top32.npz')); cm = CI[:, 0]; cc = np.exp(CL[:, 0])
lab_all = I[np.arange(len(I)), belief.argmax(1)]; lab = lab_all[hsel]; conf = belief.max(1)[hsel]
k99 = cc > 0.99
msg = (f'held imgs: agree(all) {np.mean(lab == cm):.4f} agree(committee>0.99) {np.mean(lab[k99] == cm[k99]):.4f} '
       f'| prior agree(all) {np.mean(I[hsel, 0] == cm):.4f} (c>0.99) {np.mean(I[hsel, 0][k99] == cm[k99]):.4f} '
       f'| own conf>0.99 frac {np.mean(conf > 0.99):.3f} agree {np.mean((lab == cm)[conf > 0.99]):.4f}')
print(msg, flush=True)
if g.out:
    o = np.argsort(-belief, 1); idx = np.take_along_axis(I, o, 1); prob = np.take_along_axis(belief, o, 1).astype(np.float32)
    np.savez(g.out, names=names, idx=idx.astype(np.int16), prob=prob, label=idx[:, 0], conf=prob[:, 0])
    print('saved', g.out, 'conf>0.99 frac (all imgs)', float((prob[:, 0] > 0.99).mean()))
