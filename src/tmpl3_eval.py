"""Write a pooled-format template re-ranked source with a clipped template LL (tmpl3 calibration), from tmpl2 or tmpl3 runs.
  python tmpl3_eval.py --tag tmpl3c --beta 0.1 --clip 10 [--dir tmpl2 --K 8 --R 4 (default R 4 for tmpl2 = the submitted config) --thr 0.99] [--erase 1.0] [--held_only]
-> probs/<tag>_{unl,test}_top32.npz/_names.csv. Template add on candidate k: beta * max(ll_k - max_j ll_j, -clip)
(candidates beyond K get beta * min_k of that). clip=inf reproduces tmpl2_eval write.
--dir tmpl3 reads out/tmpl3/<split>_ll_*.npz (tmpl3_run.py; may hold extra candidates K' > K for some images and an
'erase' gain); images scored with more candidates use all of them."""
import os, sys, glob, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl_lib import *
import pandas as pd


def lsm(a): return a - np.logaddexp.reduce(a, 1, keepdims=True)


def load_runs(split, dname, K=None, R=None, erase=0.0, tag=''):
    """-> ix (n,), list of per-image (cand classes, ll) ; ll = max over starts (+ erase * erasure gain)."""
    fs = sorted(glob.glob(P('out', dname, f'{split}{tag}_ll_[0-9][0-9][0-9].npz')))
    out = {}
    for f in fs:
        z = np.load(f); ll = z['ll']; C = z['C']
        if erase and 'erase' in z.files: ll = ll + erase * z['erase']
        kk = min(K or C.shape[1], C.shape[1]); rr = R or ll.shape[2]
        l = ll[:, :kk, :rr].max(2)
        for i, im in enumerate(z['ix']): out[int(im)] = (C[i, :kk], l[i])
    ix = np.array(sorted(out), dtype=np.int64); return ix, [out[i] for i in ix]


def merge(ix, runs, ix2, runs2, which=None):
    """Per (image, class) max of the two runs; images of run2 not in which (bool over ix2) are skipped."""
    D = {int(im): dict(zip(c.tolist(), l.tolist())) for im, (c, l) in zip(ix, runs)}
    for j, (im, (c, l)) in enumerate(zip(ix2, runs2)):
        if which is not None and not which[j]: continue
        if int(im) not in D: continue
        for cc, v in zip(c.tolist(), l.tolist()): D[int(im)][cc] = max(D[int(im)].get(cc, -np.inf), v)
    return ix, [(np.array(list(D[int(i)].keys())), np.array(list(D[int(i)].values()))) for i in ix]


def rerank1(Lrow, Irow, cands, l, beta, clip):
    """Lrow (32,) sorted pooled logp, Irow classes; template ll l over cands (subset of Irow)."""
    d = np.maximum(l - l.max(), -clip); add = np.full(len(Irow), beta * d.min())
    pos = {c: j for j, c in enumerate(Irow)}
    for c, v in zip(cands, d): add[pos[c]] = beta * v
    return lsm((Lrow + add)[None])[0]


def build(I, L, ix, runs, thr, beta, clip):
    IR = I.copy(); LR = L.copy().astype(np.float32); p1 = np.exp(L[:, 0])
    for im, (c, l) in zip(ix, runs):
        if p1[im] >= thr: continue
        r = rerank1(L[im], I[im], c, l, beta, clip); o = np.argsort(-r)
        IR[im] = I[im][o]; LR[im] = r[o]
    return IR, LR


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=0.1); ap.add_argument('--clip', type=float, default=10.0)
    ap.add_argument('--K', type=int, default=8); ap.add_argument('--R', type=int, default=None); ap.add_argument('--dir', default='tmpl2')
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--tag', required=True); ap.add_argument('--erase', type=float, default=0.0, help='weight of the erasure marginal gain (tmpl3 runs)')
    ap.add_argument('--k16', type=float, default=0.0, help='tmpl3 dir: add candidates 9-16 (out/tmpl3/<split>k16_*) for images with pooled top-8 mass < this')
    ap.add_argument('--extra', action='store_true', help='tmpl3 dir: merge the close-call extra starts (out/tmpl3/<split>x_*, tmpl3_extra.py)')
    ap.add_argument('--held_only', action='store_true', help='write only the held (unl) file and copy tmpl2 test (quick held screening)')
    g = ap.parse_args(); d = pooled()
    for split in ['held', 'test']:
        tag = 'unl' if split == 'held' else 'test'
        if split == 'test' and g.held_only:
            import shutil
            for ext in ['_top32.npz', '_names.csv']: shutil.copy(P('probs', f'tmpl2_test{ext}'), P('probs', f'{g.tag}_test{ext}'))
            print('test: copied tmpl2 test source'); continue
        I, L, names = (d['Ih'], d['Lh'], d['hn']) if split == 'held' else (d['It'], d['Lt'], d['tn'])
        ix, runs = load_runs(split, g.dir, g.K if g.dir == 'tmpl2' else None, g.R or (4 if g.dir == 'tmpl2' else None), g.erase)
        if g.dir == 'tmpl3' and g.k16 > 0:
            for kt in ['k16', 'k16b']:
                ix2, r2 = load_runs(split, 'tmpl3', None, g.R, g.erase, tag=kt); m8 = np.exp(L[ix2, :8]).sum(1) < g.k16
                ix, runs = merge(ix, runs, ix2, r2, m8); print(split, kt, 'candidates added for', m8.sum(), 'images')
        if g.dir == 'tmpl3' and g.extra:
            ix2, r2 = load_runs(split, 'tmpl3', None, None, g.erase, tag='x'); ix, runs = merge(ix, runs, ix2, r2); print(split, 'extra starts for', len(ix2), 'images')
        need = np.where(np.exp(L[:, 0]) < g.thr)[0]; miss = np.setdiff1d(need, ix); assert len(miss) == 0, f'{split}: {len(miss)} not scored'
        for im, (c, _) in zip(ix[:50], runs[:50]): assert np.isin(c, I[im]).all()
        IR, LR = build(I, L, ix, runs, g.thr, g.beta, g.clip)
        print(split, 'scored', len(ix), 're-ranked', (np.exp(L[ix, 0]) < g.thr).sum())
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
