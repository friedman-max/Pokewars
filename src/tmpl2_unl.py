"""tmpl2 template re-ranking of the NON-HELD unlabeled-train images, for v5 pseudo-labels (pseudo5.py --prior_file).
Base posterior = the pseudo3 CNN prior pool (out/pseudo3/prior_<tags>.npz, cnn1,cnn2a,cnn2b loglin fit on held vs committee;
no battle results). Images in scope: non-held unlabeled images with prior p1 < --thr; held images keep the base prior
(they also appear in held rows, which makes their effect on the held eval unrepresentative of test).
  NT=2 python tmpl2_unl.py run --part 0 --nparts 2       -> out/pseudo5/tmpl_nh/unl_ll_<chunk>.npz   (K 8, R 4 as for test)
  python tmpl2_unl.py write --beta 0.03                    -> out/pseudo5/prior_tmpl2nh.npz (I, L for all unl images)"""
import os, sys, glob, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import pandas as pd
OUTD = P('out', 'pseudo5', 'tmpl_nh'); os.makedirs(OUTD, exist_ok=True)


def base(tags):
    z = np.load(P('out', 'pseudo3', f'prior_{"_".join(tags)}.npz'), allow_pickle=True)
    names = pd.read_csv(P('probs', 'cnn1_unl_names.csv')).iloc[:, 0].values
    hs = set(held_names()); nh = np.array([n not in hs for n in names])
    return z['I'].astype(np.int64), z['L'].astype(np.float32), names, nh


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['run', 'write'])
    ap.add_argument('--tags', default='cnn1,cnn2a,cnn2b'); ap.add_argument('--thr', type=float, default=0.99)
    ap.add_argument('--K', type=int, default=8); ap.add_argument('--R', type=int, default=4); ap.add_argument('--steps', type=int, default=100)
    ap.add_argument('--prior', type=float, default=1.0); ap.add_argument('--chunk', type=int, default=500)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1)
    ap.add_argument('--beta', type=float, default=0.03); ap.add_argument('--out', default=P('out', 'pseudo5', 'prior_tmpl2nh.npz'))
    g = ap.parse_args(); tags = g.tags.split(',')
    I, L, names, nh = base(tags); p1 = np.exp(L[:, 0])
    sel = np.where(nh & (p1 < g.thr))[0]; sel = sel[np.argsort(p1[sel], kind='stable')]
    print('non-held uncertain images', len(sel), flush=True)
    if g.mode == 'run':
        from tmpl2_score import coarse, refine, prep
        cv, M = class_variants()
        for ci, s0 in enumerate(range(0, len(sel), g.chunk)):
            if ci % g.nparts != g.part: continue
            f = os.path.join(OUTD, f'unl_ll_{ci:03d}.npz')
            if os.path.exists(f): continue
            t0 = time.time(); ix = sel[s0:s0 + g.chunk]; C = I[ix, :g.K]; n = len(ix)
            X = images(names[ix], 'train'); Xi, _ = prep(X)
            pairs = np.array([(k, c) for k in range(n) for c in C[k]])
            rho, S = coarse(Xi, pairs, cv, M, R=g.R, log=False); t1 = time.time()
            ll, par = refine(X, pairs[:, 0].repeat(g.R), S.reshape(-1, 6), M, steps=g.steps, prior=g.prior, chunk=4096)
            np.savez(f + '.tmp.npz', ix=ix, C=C, ll=ll.reshape(n, g.K, g.R))
            os.replace(f + '.tmp.npz', f)
            print(f'chunk {ci} n={n} coarse {t1 - t0:.0f}s refine {time.time() - t1:.0f}s', flush=True)
    else:
        from tmpl2_eval import rerank
        zs = [np.load(f) for f in sorted(glob.glob(os.path.join(OUTD, 'unl_ll_[0-9][0-9][0-9].npz')))]
        ix = np.concatenate([z['ix'] for z in zs]); C = np.concatenate([z['C'] for z in zs]); ll = np.concatenate([z['ll'] for z in zs]).max(2)
        assert len(np.setdiff1d(sel, ix)) == 0, 'not all in-scope images scored'
        assert (I[ix, :C.shape[1]] == C).all()
        r = rerank(L[ix], ll, g.beta); o = np.argsort(-r, 1)
        IR = I.copy(); LR = L.copy(); IR[ix] = np.take_along_axis(I[ix], o, 1); LR[ix] = np.take_along_axis(r, o, 1)
        print('re-scored', len(ix), 'images; top-1 changed', int((IR[ix, 0] != I[ix, 0]).sum()))
        np.savez(g.out, I=IR, L=LR, tags=np.array(tags), beta=g.beta)
        print('saved', g.out)
