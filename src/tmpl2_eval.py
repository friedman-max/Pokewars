"""Evaluate tmpl2 template log-lik (out/tmpl2) on held uncertain images and write the pooled-format re-ranked source.
  python tmpl2_eval.py eval [--K 16 --R 8]      accuracy vs truth proxy (v3 conf>.99), beta sweep on split halves
  python tmpl2_eval.py write --beta 0.03 --K 16 --R 8 [--thr 0.99] [--tag tmpl2] [--neutral_test]
     -> probs/<tag>_{unl,test}_top32.npz/_names.csv : pooled posterior (cnn1,cnn2a,cnn3a,knn2b; tmpl_lib.pooled) with
        beta*(ll - max ll) added on the first K candidates (others get beta*(min-max)), for images with pooled p1 < thr;
        all other images keep the pooled posterior (same format as tmplR)."""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import pandas as pd
OUT2 = P('out', 'tmpl2')


def load_ll(split, K=None, R=None, tag=''):
    fs = sorted(glob.glob(os.path.join(OUT2, f'{split}{tag}_ll_[0-9][0-9][0-9].npz')))
    zs = [np.load(f) for f in fs]
    cat = lambda k: np.concatenate([z[k] for z in zs])
    ix, C, ll, sig, ang = cat('ix'), cat('C'), cat('ll'), cat('sig'), cat('ang')
    K = K or C.shape[1]; R = R or ll.shape[2]
    ll = ll[:, :K, :R]; b = ll.argmax(2)[..., None]
    o = np.argsort(ix); C = C[o, :K]
    return ix[o], C, ll.max(2)[o], np.take_along_axis(sig[:, :K, :R], b, 2)[..., 0][o], np.take_along_axis(ang[:, :K, :R], b, 2)[..., 0][o]


def lsm(a): return a - np.logaddexp.reduce(a, 1, keepdims=True)


def rerank(L, l, beta):
    """L (n,32) pooled logp of the n images, l (n,K) template ll on their first K candidates -> (n,32) new logp (unsorted)."""
    K = l.shape[1]; beta = np.broadcast_to(np.asarray(beta, float).reshape(-1, 1), (len(l), 1))
    d = l - l.max(1, keepdims=True)
    add = np.concatenate([beta * d, np.repeat(beta * d.min(1, keepdims=True), L.shape[1] - K, 1)], 1)
    return lsm(L + add)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['eval', 'write'])
    ap.add_argument('--beta', type=float, default=0.03); ap.add_argument('--K', type=int, default=None); ap.add_argument('--R', type=int, default=None)
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--tag', default='tmpl2'); ap.add_argument('--neutral_test', action='store_true')
    g = ap.parse_args(); d = pooled()
    if g.mode == 'eval':
        ix, C, l, sig, ang = load_ll('held', g.K, g.R); tl, tc = truth_held(d['hn']); y = tl[ix]; ok = tc[ix] > 0.99
        K = C.shape[1]; n = len(ix); Lp = d['Lh'][ix]; inK = (C == y[:, None]).any(1); p1 = np.exp(Lp[:, 0])
        top = lambda s: d['Ih'][ix][np.arange(n), s.argmax(1)]
        acc = lambda s, m: (top(s) == y)[m].mean()
        tier = np.digitize(sig[np.arange(n), l.argmax(1)], [22, 31])
        print(f'held uncertain n={n}, truth-proxy ok {ok.sum()}, true in top{K} {inK[ok].mean():.4f}, p1 range {p1.min():.3f}-{p1.max():.4f}')
        print(f'pooled acc {acc(Lp, ok):.4f}  template-only acc {(C[np.arange(n), l.argmax(1)] == y)[ok].mean():.4f}  (ok&inK: {(C[np.arange(n), l.argmax(1)] == y)[ok & inK].mean():.4f})')
        for t in range(3): m = ok & (tier == t); print(f'  est tier {t} (sigma) n={m.sum()} pooled {acc(Lp, m):.4f} tmpl {(C[np.arange(n), l.argmax(1)] == y)[m].mean():.4f} |ang|>60 {(np.abs(ang[np.arange(n), l.argmax(1)]) > 60)[m].mean():.3f}')
        h = [ok & (ix % 2 == 0), ok & (ix % 2 == 1)]
        for thr in sorted({0.9, 0.99, 0.999, float(p1.max()) + 1e-9}):
            if thr > p1.max() + 1e-6: continue
            sc = p1 < thr; print(f'-- scope p1 < {thr:.4g} ({sc.sum()} images)')
            for b in [0, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.15, 0.2, 0.3]:
                s = Lp.copy(); s[sc] = rerank(Lp[sc], l[sc], b)
                nll = -np.mean(np.where(d['Ih'][ix] == y[:, None], s, 0).sum(1)[ok & (d['Ih'][ix] == y[:, None]).any(1)])
                print(f'beta {b:<5} acc all {acc(s, ok):.4f}  halves {acc(s, h[0]):.4f} / {acc(s, h[1]):.4f}   nll {nll:.4f}')
        raise SystemExit
    for split in ['held', 'test']:
        I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
        names = d['hn'] if split == 'held' else d['tn']
        IR = I.copy(); LR = L.copy().astype(np.float32)
        if split == 'test' and g.neutral_test: print('test: neutral (pooled) source')
        else:
            ix, C, l, _, _ = load_ll(split, g.K, g.R); K = C.shape[1]
            assert (I[ix, :K] == C).all()
            p1 = np.exp(L[:, 0]); need = np.where(p1 < g.thr)[0]
            miss = np.setdiff1d(need, ix); assert len(miss) == 0, f'{split}: {len(miss)} images in scope not scored'
            m = p1[ix] < g.thr; ix, l = ix[m], l[m]
            r = rerank(L[ix], l, g.beta); o = np.argsort(-r, 1)
            IR[ix] = np.take_along_axis(I[ix], o, 1); LR[ix] = np.take_along_axis(r, o, 1)
            print(split, 're-scored', len(ix), 'images')
        tag = 'unl' if split == 'held' else 'test'
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
