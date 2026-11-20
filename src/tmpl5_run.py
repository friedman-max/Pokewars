"""tmpl5 re-scoring of the template candidates with the re-estimated random-erasure prior (tmpl5_erase: rect sides
U{2..9} px, first erasure p .9, second p .5, empirical-Bayes on real truth fits; old model U(2.5..6.5), p .8/.35) and the
extended mask set (out/tmpl5/assets: + HOME female and cosmetic-form artwork/HOME silhouettes).
For every in-scope image (pooled top-1 < .99) and every class already scored by tmpl3/tmpl4 (16 per image), the best
--top starts by the tmpl4 score (ll + .9 erase - vpen, over all tmpl3/tmpl4 runs; 1 start for classes > --far nats
behind) are re-fitted (refine3 is deterministic given the start, so ll reproduces the stored ll) and scored with both the
old and the new erasure marginal; classes with new mask variants also get --Rn coarse4 starts on those variants.
Images in index order, resumable chunks: NT=2 python tmpl5_run.py held|test --part 0 --nparts 2 -> out/tmpl5/<split>_<chunk>.npz"""
import os, sys, argparse, time, json, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl4_eval import DIRS3
import torch
import tmpl4_score as t4
from tmpl3_score import refine3, erase_marginal
from tmpl5_erase import marg_w
O5 = P('out', 'tmpl5'); A5 = P('out', 'tmpl5', 'assets')
EHW = [(h, w) for h in range(2, 10) for w in range(2, 10)]; EKW = dict(pe=0.9, pe2=0.5, hw=EHW, logw=np.zeros(len(EHW)), pad=0)


def variants5():
    c2d = np.load(os.path.join(A, 'class_to_dex_checked.npy'))
    spo = {int(k): v for k, v in json.load(open(os.path.join(A, 'species_variants.json'))).items()}
    spn = {int(k): v for k, v in json.load(open(os.path.join(A5, 'species_variants.json'))).items()}
    M = np.load(os.path.join(A5, 'masks.npz'))['masks']
    cv_new = [[v for v in spn.get(int(c2d[c]), []) if v not in set(spo.get(int(c2d[c]), []))] for c in range(1025)]
    return cv_new, M


def gather(split, need, top=2, far=15.0, lam=0.9, vpen=(0, 0, 2, 2)):
    """-> dict (im, c) -> list of (score, start row (6,)) best `top` (1 if > far behind the image's best)."""
    need = set(int(i) for i in need); D = {}; vk = vkind(); vp = np.asarray(vpen, np.float32)
    fs = [f for dn, tags in (DIRS3, ('tmpl4', ('y',))) for t in tags for f in sorted(glob.glob(P('out', dn, f'{split}{t}_ll_[0-9][0-9][0-9].npz')))]
    for f in fs:
        z = np.load(f); ZS, ZC, Zix = z['S'], z['C'], z['ix']
        s = z['ll'] + lam * z['erase'] - vp[vk[ZS[..., 0].astype(np.int64)]]
        o = np.argsort(-s, 2)[..., :top]
        for i, im in enumerate(Zix.tolist()):
            if im not in need: continue
            for j, c in enumerate(ZC[i].tolist()):
                L = D.setdefault((im, c), [])
                for k in o[i, j]: L.append((float(s[i, j, k]), ZS[i, j, k].copy()))
        del z, ZS, s, o
    best = {}
    for (im, c), L in D.items(): best[im] = max(best.get(im, -1e18), max(x[0] for x in L))
    out = {}
    for (im, c), L in D.items():
        L.sort(key=lambda x: -x[0]); u = []
        for x in L:
            if not any(np.array_equal(x[1], y[1]) for y in u): u.append(x)
        n = top if L[0][0] > best[im] - far else 1
        out[(im, c)] = u[:n]
    return out


def score_chunk(X, img, S, M, chunk=4096):
    """refine3 fits of starts S for images img -> ll, erase_old, erase_new, params."""
    ll, par, mu = refine3(X, img, S, M, chunk=chunk, erase=True, ret_mu=True)
    x = torch.tensor(X[img].astype(np.float32)); valid = (~((x == 25) | (x == 245))).float(); en = []
    with torch.no_grad():
        for s0 in range(0, len(S), 4096):
            sl = slice(s0, s0 + 4096)
            en.append(marg_w(x[sl], torch.tensor(mu[sl]), torch.tensor(par['bg'][sl]), torch.tensor(par['sig'][sl]), torch.tensor(par['eps'][sl]), valid[sl], **EKW).numpy())
    return ll, par['erase'], np.concatenate(en), par, edge_delta(X[img], mu, par['sig'])


KAP = (0.25, 0.4, 0.55)


def edge_delta(X, mu, sig, kap=KAP):
    """Post-hoc edge-jitter likelihood correction at the fitted model: per-pixel variance sig^2 + (kap |grad mu|)^2
    instead of sig^2 (Gaussian part only; S&P / clipped pixels excluded). Real truth fits show ~1.27x residual variance
    on silhouette edges vs 1.0 for synthetic (out/tmpl5/acorr, edge_k.py; EB optimum kap ~ .35-.5 px). -> (n, len(kap))"""
    X = X.astype(np.float32); gy, gx = np.gradient(mu, axis=(1, 2)); g2 = gx ** 2 + gy ** 2
    v = ~((X == 25) | (X == 245) | (X <= 0) | (X >= 255)); r2 = (X - mu) ** 2; s2 = (sig ** 2)[:, None, None]
    out = []
    for k in kap:
        var = s2 + k * k * g2
        out.append(((-0.5 * r2 / var - 0.5 * np.log(var) + 0.5 * r2 / s2 + 0.5 * np.log(s2)) * v).sum((1, 2)))
    return np.stack(out, 1).astype(np.float32)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('split', choices=['held', 'test'])
    ap.add_argument('--thr', type=float, default=0.99); ap.add_argument('--top', type=int, default=2); ap.add_argument('--far', type=float, default=15.0)
    ap.add_argument('--Rn', type=int, default=4); ap.add_argument('--chunk', type=int, default=400)
    ap.add_argument('--part', type=int, default=0); ap.add_argument('--nparts', type=int, default=1); ap.add_argument('--max_chunks', type=int, default=9999)
    g = ap.parse_args(); d = pooled(); cv_new, M = variants5()
    names = d['hn'] if g.split == 'held' else d['tn']; L = d['Lh'] if g.split == 'held' else d['Lt']
    sel = np.where(np.exp(L[:, 0]) < g.thr)[0]
    todo = [ci for ci, s0 in enumerate(range(0, len(sel), g.chunk)) if ci % g.nparts == g.part and ci < g.max_chunks
            and not os.path.exists(os.path.join(O5, f'{g.split}_{ci:03d}.npz'))]
    print(g.split, 'images', len(sel), 'chunks todo', todo, flush=True)
    if not todo: raise SystemExit
    t0 = time.time(); G = gather(g.split, sel[np.concatenate([np.arange(ci * g.chunk, min(len(sel), (ci + 1) * g.chunk)) for ci in todo])], g.top, g.far)
    print(f'gathered {len(G)} pairs {time.time() - t0:.0f}s', flush=True)
    for ci in todo:
        f = os.path.join(O5, f'{g.split}_{ci:03d}.npz'); t0 = time.time()
        ix = sel[ci * g.chunk:(ci + 1) * g.chunk]; X = images(names[ix], 'train' if g.split == 'held' else 'test')
        img, cls, S, src = [], [], [], []
        pos = {int(im): k for k, im in enumerate(ix)}
        for (im, c), Ls in G.items():
            if im not in pos: continue
            for sc, st in Ls: img.append(pos[im]); cls.append(c); S.append(st); src.append(0)
        # new mask variants: coarse4 starts restricted to the new variants
        pn = sorted({(pos[im], c) for (im, c) in G if im in pos and cv_new[c]})
        if pn:
            Xi, _ = t4.prep(X); pn = np.array(pn)
            _, Sn = t4.coarse4(Xi, pn, cv_new, M, R=g.Rn)
            for (k, c), ss in zip(pn, Sn):
                for st in ss: img.append(k); cls.append(c); S.append(st); src.append(1)
        img, cls, S, src = np.array(img), np.array(cls), np.array(S, np.float32), np.array(src, np.int8)
        ll, eo, en, par, ed = score_chunk(X, img, S, M)
        np.savez(f + '.tmp.npz', ix=ix, img=img, cls=cls, S=S, src=src, ll=ll, erase=eo.astype(np.float32), erase5=en.astype(np.float32), edge=ed, kap=np.array(KAP),
                 **{k: par[k].astype(np.float32) for k in ['ang', 'sig', 'blur', 'scale', 'tx', 'ty', 'shear', 'eps']})
        os.replace(f + '.tmp.npz', f)
        print(f'chunk {ci} images {len(ix)} fits {len(S)} (new-variant {int(src.sum())}) {time.time() - t0:.0f}s', flush=True)
