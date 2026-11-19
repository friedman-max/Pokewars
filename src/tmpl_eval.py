"""Evaluate template log-lik on held uncertain images and write pooled-format sources.
  python tmpl_eval.py eval                 accuracy (truth proxy v3 conf>.99, analysis only), beta tuned on split halves
  python tmpl_eval.py write --tau 0.05 --beta 0.02
     -> probs/tmplL_{unl,test}_top32.npz/_names.csv : template-only source (softmax(tau*ll) over the K candidates,
        other pooled-top-32 classes at the candidates' min; certain images uniform -> neutral under log-linear pooling)
     -> probs/tmplR_{unl,test}_top32.npz/_names.csv : re-ranked pooled posterior (pooled + beta*ll on candidates;
        certain images keep the pooled posterior)"""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import pandas as pd


def load_ll(split, agg='max'):
    fs = sorted(glob.glob(os.path.join(OUT, f'{split}_ll_*.npz')))
    zs = [np.load(f) for f in fs]
    ix = np.concatenate([z['ix'] for z in zs]); C = np.concatenate([z['C'] for z in zs]); ll = np.concatenate([z['ll'] for z in zs])
    l = ll.max(2) if agg == 'max' else np.logaddexp.reduce(ll, 2)
    return ix, C, l


def lsm(a): return a - np.logaddexp.reduce(a, 1, keepdims=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['eval', 'write'])
    ap.add_argument('--tau', type=float, default=0.05); ap.add_argument('--beta', type=float, default=0.02); ap.add_argument('--agg', default='max')
    g = ap.parse_args(); d = pooled()
    if g.mode == 'eval':
        ix, C, l = load_ll('held', g.agg); tl, tc = truth_held(d['hn']); y = tl[ix]; ok = tc[ix] > 0.99
        K = C.shape[1]; Lp = d['Lh'][ix, :K]; n = len(ix); inK = (C == y[:, None]).any(1)
        acc = lambda s, m: (C[np.arange(n), s.argmax(1)] == y)[m].mean()
        print(f'held uncertain n={n}, truth-proxy ok {ok.sum()}, true in top{K} {inK[ok].mean():.4f}')
        print(f'pooled acc {acc(Lp, ok):.4f}  template-only acc {acc(l, ok):.4f}  (pooled top-1 p<0.9: pooled {acc(Lp, ok & (Lp[:, 0] < np.log(.9))):.4f} tmpl {acc(l, ok & (Lp[:, 0] < np.log(.9))):.4f})')
        h = [ok & (ix % 2 == 0), ok & (ix % 2 == 1)]
        for b in [0, 0.001, 0.003, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2]:
            s = Lp + b * (l - l.max(1, keepdims=True))
            print(f'beta {b:<6} comb acc all {acc(s, ok):.4f}  halves {acc(s, h[0]):.4f} / {acc(s, h[1]):.4f}   nll {-np.mean(np.where(C == y[:, None], lsm(s), 0).sum(1)[ok & inK]):.4f}')
        raise SystemExit
    for split in ['held', 'test']:
        I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
        names = d['hn'] if split == 'held' else d['tn']
        if not glob.glob(os.path.join(OUT, f'{split}_ll_*.npz')):   # not computed yet -> neutral source
            print(split, 'no template scores: writing neutral source'); K = 8; ix = np.zeros(0, int); C = np.zeros((0, K), int); l = np.zeros((0, K))
        else: ix, C, l = load_ll(split, g.agg); K = C.shape[1]
        assert (I[ix, :K] == C).all()
        # template-only source
        IL = I.copy(); LL = np.full(L.shape, -np.log(32), np.float32)
        s = g.tau * (l - l.max(1, keepdims=True)); full = np.concatenate([s, np.repeat(s.min(1, keepdims=True), 32 - K, 1)], 1)
        full = lsm(full); o = np.argsort(-full, 1); IL[ix] = np.take_along_axis(I[ix], o, 1); LL[ix] = np.take_along_axis(full, o, 1)
        # re-ranked pooled posterior
        IR = I.copy(); LR = L.copy().astype(np.float32)
        add = np.concatenate([g.beta * (l - l.max(1, keepdims=True)), np.repeat(g.beta * (l.min(1, keepdims=True) - l.max(1, keepdims=True)), 32 - K, 1)], 1)
        r = lsm(L[ix] + add); o = np.argsort(-r, 1); IR[ix] = np.take_along_axis(I[ix], o, 1); LR[ix] = np.take_along_axis(r, o, 1)
        tag = 'unl' if split == 'held' else 'test'
        for nm, (II, LLL) in [('tmplL', (IL, LL)), ('tmplR', (IR, LR))]:
            np.savez_compressed(P('probs', f'{nm}_{tag}_top32.npz'), idx=II.astype(np.int16), logp=LLL.astype(np.float32))
            pd.DataFrame({'image': names}).to_csv(P('probs', f'{nm}_{tag}_names.csv'), index=False)
        print(split, 'written', len(ix), 'uncertain images re-scored')
