"""Transductive kNN / prototype classifier on penultimate CNN embeddings (out/knn/<emb>_{train,test}_emb.npy).
Memory = labeled-train images (true labels) + non-held unlabeled-train images with confident NOHELD v3 pseudo labels
(out/pseudo3/v3_noheld_top.npz, conf > --mconf). Held images are never in memory. Optional --tmem c: also add test
images whose committee top-1 prob > c (transductive) -- held queries then also get other held images with noheld conf > c
(leave-self-out), to keep held/test symmetric.
Queries: held images (pipeline.held_names) and all test images (sorted order).
  python knn_score.py --emb cnn2b --method proto|knn [--k 20 --tau 0.05 --s 30] --out_tag knn2b [--eval]
-> out/knn/<out_tag>_unl_top32.npz + _unl_names.csv (held images), _test_top32.npz + _test_names.csv."""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ[v] = '2'
import argparse, time, numpy as np, pandas as pd, torch
torch.set_num_threads(2)
from pipeline import P, held_names, test_pairs, load_topk, N


def norm(E): return E / np.linalg.norm(E, axis=1, keepdims=True).clip(1e-6)


def train_labels(mconf):
    names = np.array(['images/train/' + s for s in open(P('data', 'images', 'train_names.txt')).read().split()])
    pos = {n: i for i, n in enumerate(names)}
    tr = pd.read_csv(P('data', 'train.csv'))
    lab = tr.dropna(subset=['pokemon_id1'])
    y = np.full(len(names), -1, np.int64)
    for c, l in [('noisy_image1', 'pokemon_id1'), ('noisy_image2', 'pokemon_id2')]:
        y[[pos[n] for n in lab[c]]] = lab[l].values.astype(int) - 1
    nlab = (y >= 0).sum()
    z = np.load(P('out', 'pseudo3', 'v3_noheld_top.npz'), allow_pickle=True)
    hn = held_names(); hset = set(hn)
    zi = np.array([pos[n] for n in z['names']]); keep = (z['conf'] > mconf) & np.array([n not in hset for n in z['names']]) & (y[zi] < 0)
    y[zi[keep]] = z['label'][keep]
    hidx = np.array([pos[n] for n in hn])
    assert (y[hidx] < 0).all()
    # noheld labels for held images (only used for leave-self-out transductive memory)
    hz = {n: (l, c) for n, l, c in zip(z['names'], z['label'], z['conf'])}
    hl = np.array([hz[n][0] for n in hn]); hc = np.array([hz[n][1] for n in hn])
    print(f'memory: {nlab} labeled + {keep.sum()} pseudo (conf>{mconf}); held queries {len(hidx)}', flush=True)
    return names, y, hn, hidx, hl, hc


def scores(Q, Mem, ym, method, k, tau, s, protos=None, self_mask=None, chunk=2048):
    """Return top-32 (idx int16, logp float32) per query."""
    I = np.zeros((len(Q), 32), np.int16); L = np.zeros((len(Q), 32), np.float32)
    Mt = torch.from_numpy(Mem if method == 'knn' else protos); ymt = None if ym is None else torch.from_numpy(ym)
    for a in range(0, len(Q), chunk):
        q = torch.from_numpy(Q[a:a + chunk]); S = q @ Mt.T
        if method == 'proto':
            lo = (s * S).log_softmax(1)
        else:
            if self_mask is not None:
                sm = self_mask[a:a + chunk]; r = np.where(sm >= 0)[0]
                S[torch.from_numpy(r), torch.from_numpy(sm[r])] = -9
            v, j = S.topk(k, 1); w = ((v - v[:, :1]) / tau).exp()
            sc = torch.zeros(len(q), N).scatter_add_(1, ymt[j], w)
            # smoothed: floor mass eps spread over all classes
            sc = sc / sc.sum(1, keepdim=True); lo = (sc + 1e-4).log(); lo = lo - lo.logsumexp(1, keepdim=True)
        v, i = lo.topk(32, 1); I[a:a + chunk] = i.numpy(); L[a:a + chunk] = v.numpy()
    return I, L


def proxy_truth(hn):
    z = np.load(P('out', 'pseudo3', 'v3_top.npz'), allow_pickle=True); pos = {n: i for i, n in enumerate(z['names'])}
    s = np.array([pos[n] for n in hn]); return z['label'][s], z['conf'][s] > 0.99


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--emb', default='cnn2b'); ap.add_argument('--method', default='knn')
    ap.add_argument('--k', type=int, default=20); ap.add_argument('--tau', type=float, default=0.05); ap.add_argument('--s', type=float, default=30)
    ap.add_argument('--mconf', type=float, default=0.99); ap.add_argument('--tmem', type=float, default=0)
    ap.add_argument('--center', type=int, default=1); ap.add_argument('--out_tag', default=None)
    ap.add_argument('--eval', action='store_true'); ap.add_argument('--held_only', action='store_true')
    ap.add_argument('--grid', default=None, help='knn: "k1,k2;tau1,tau2"  proto: "s1,s2" (held eval only)')
    g = ap.parse_args(); t0 = time.time()
    names, y, hn, hidx, hl, hc = train_labels(g.mconf)
    Etr = np.load(P('out', 'knn', f'{g.emb}_train_emb.npy')).astype(np.float32)
    Ete = None if g.held_only and not g.tmem else np.load(P('out', 'knn', f'{g.emb}_test_emb.npy')).astype(np.float32)
    mu = Etr[y >= 0].mean(0) if g.center else 0
    Etr = norm(Etr - mu); Ete = None if Ete is None else norm(Ete - mu)
    mem = np.where(y >= 0)[0]; Mem, ym = Etr[mem], y[mem]
    Qh = Etr[hidx]; self_mask = None
    if g.tmem:
        ct, _ = test_pairs()
        CI, CL = load_topk(P('probs', 'committee_test_top32.npz')); tsel = np.exp(CL[:, 0]) > g.tmem
        hs = hc > g.tmem
        Mem_t = np.concatenate([Mem, Ete[tsel]]); ym_t = np.concatenate([ym, CI[tsel, 0]])
        Mem_h = np.concatenate([Mem, Qh[hs]]); ym_h = np.concatenate([ym, hl[hs]])
        self_mask = np.full(len(hidx), -1); self_mask[hs] = len(Mem) + np.arange(hs.sum())
        print(f'transductive: +{tsel.sum()} test for test queries, +{hs.sum()} held (leave-self-out) for held queries')
    else:
        Mem_t = Mem_h = Mem; ym_t = ym_h = ym

    def protos_of(M, yy):
        Pm = np.zeros((N, M.shape[1]), np.float32); np.add.at(Pm, yy, M); return norm(Pm)

    lab, ok = proxy_truth(hn)
    cI, cL = load_topk(P('probs', 'cnn2b_unl_top32.npz')); un = pd.read_csv(P('probs', 'cnn2b_unl_names.csv')).iloc[:, 0].values
    pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in hn]); cI, cL = cI[sel], cL[sel]

    def report(I, L, tag):
        hit = I[ok] == lab[ok, None]; nll = -np.where(hit.any(1), (hit * L[ok]).sum(1), np.log(1e-6)).mean()
        print(f'{tag}: held top1 {np.mean(I[ok, 0] == lab[ok]):.4f}  top5 {hit[:, :5].any(1).mean():.4f}  nll {nll:.4f}'
              f'  agree cnn2b {np.mean(I[:, 0] == cI[:, 0]):.4f}  ({time.time() - t0:.0f}s)', flush=True)

    hit = cI[ok] == lab[ok, None]
    print(f'cnn2b softmax: held top1 {np.mean(cI[ok, 0] == lab[ok]):.4f} top5 {hit[:, :5].any(1).mean():.4f} nll {-np.where(hit.any(1), (hit * cL[ok]).sum(1), np.log(1e-6)).mean():.4f} (n={ok.sum()})')
    Ph = protos_of(Mem_h, ym_h) if g.method == 'proto' else None
    if g.grid:
        if g.method == 'knn':
            ks, taus = g.grid.split(';')
            for k in map(int, ks.split(',')):
                for tau in map(float, taus.split(',')):
                    report(*scores(Qh, Mem_h, ym_h, 'knn', k, tau, 0, self_mask=self_mask), f'knn k{k} tau{tau}')
        else:
            for s in map(float, g.grid.split(',')):
                report(*scores(Qh, None, None, 'proto', 0, 0, s, protos=Ph), f'proto s{s}')
        raise SystemExit
    Ih, Lh = scores(Qh, Mem_h, ym_h, g.method, g.k, g.tau, g.s, protos=Ph, self_mask=self_mask)
    report(Ih, Lh, f'{g.method}')
    if g.out_tag:
        np.savez(P('out', 'knn', f'{g.out_tag}_unl_top32.npz'), idx=Ih, logp=Lh.astype(np.float16))
        pd.Series(hn).to_csv(P('out', 'knn', f'{g.out_tag}_unl_names.csv'), index=False)
    if g.held_only: raise SystemExit
    Pt = protos_of(Mem_t, ym_t) if g.method == 'proto' else None
    It, Lt = scores(Ete, Mem_t, ym_t, g.method, g.k, g.tau, g.s, protos=Pt)
    CI, CL = load_topk(P('probs', 'committee_test_top32.npz')); C2, _ = load_topk(P('probs', 'cnn2b_test_top32.npz'))
    print(f'test: top1 agree committee {np.mean(It[:, 0] == CI[:, 0]):.4f}  cnn2b {np.mean(It[:, 0] == C2[:, 0]):.4f}  ({time.time() - t0:.0f}s)')
    if g.out_tag:
        _, tn = test_pairs()
        np.savez(P('out', 'knn', f'{g.out_tag}_test_top32.npz'), idx=It, logp=Lt.astype(np.float16))
        pd.Series(tn).to_csv(P('out', 'knn', f'{g.out_tag}_test_names.csv'), index=False)
        print('wrote', g.out_tag)
