"""Fast tmpl6 screen: re-fit every tmpl5 start of the first --n truth-proxy images (v3 conf > .99) of held chunk --chunk
with a refine6 config and report template-only accuracy / truncated truth gap (score = ll + lam*erase - vpen), next to
tmpl5's own score (ll + .9 erase5 + edge kap .25 - vpen) on the same images.
  NT=2 python tmpl6_screen.py --chunk 0 --n 120 --cfg a2 [--cfg n2 ...]"""
import os, sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl5_run import variants5
from tmpl5_eval import vkind5
from tmpl6_run import CFG
from tmpl6_lib import refine6


def metrics(img, cls, s, t):
    acc, gap = [], []
    for k in np.unique(img):
        m = img == k; c = cls[m]; v = s[m]; best = {}
        for cc, vv in zip(c, v): best[cc] = max(best.get(cc, -1e18), vv)
        if t[k] not in best: continue
        mx = max(best.values()); acc.append(max(best, key=best.get) == t[k]); gap.append(min(mx - best[t[k]], 30))
    gap = np.array(gap); return f'n {len(acc)} acc {np.mean(acc):.4f} gap {gap.sum():.0f} #>10 {(gap > 10).sum()} #>3 {(gap > 3).sum()}'


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--chunk', type=int, default=0); ap.add_argument('--n', type=int, default=120)
    ap.add_argument('--cfg', action='append', default=[]); g = ap.parse_args()
    d = pooled(); tl, tc = truth_held(d['hn']); _, M = variants5(); vk = vkind5(); vp = np.array([0, 0, 2, 2, 0, 0, 0], np.float32)
    z = np.load(P('out', 'tmpl5', f'held_{g.chunk:03d}.npz')); ix = z['ix']
    okim = [k for k in range(len(ix)) if tc[ix[k]] > 0.99][:g.n]; sel = np.isin(z['img'], okim)
    img, cls, S = z['img'][sel], z['cls'][sel], z['S'][sel]; t = tl[ix]; pen = vp[vk[S[:, 0].astype(int)]]
    print('fits', sel.sum(), '| tmpl5:', metrics(img, cls, (z['ll'] + 0.9 * z['erase5'] + z['edge'][:, 0])[sel] - pen, t), flush=True)
    X = images(d['hn'][ix], 'train')
    for c in g.cfg:
        t0 = time.time(); ll, par = refine6(X, img, S, M, **CFG[c])
        np.savez(P('out', 'tmpl6', f'screen_{c}_{g.chunk}_{g.n}.npz'), sel=sel, ll=ll, **par)
        for lam in (0.7, 0.9, 1.0): print(f'{c} lam {lam}:', metrics(img, cls, ll + lam * par['erase'] - pen, t), f'{time.time() - t0:.0f}s', flush=True)
