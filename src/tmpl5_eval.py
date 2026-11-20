"""Write the tmpl5 pooled-format source from out/tmpl5/<split>_*.npz (tmpl5_run): per (image, class) score
s = max over starts of ll + lam * erase5 - vpen[kind] (erase5 = re-estimated erasure marginal; --erase old uses the
tmpl3 marginal = tmpl4 recipe), template add beta * max(s - max s, -clip) on the pooled posterior for in-scope images.
  python tmpl5_eval.py --tag tmpl5 --beta 0.35 --clip 8 --lam 0.9 --vpen 0,0,2,2 [--newpen 0,0,0] [--nonew] [--edge 1] [--eval] [--held_only]
--held_only copies the tmpl4 test source (screening only: held then reads tmpl4 test exclusions)."""
import os, sys, argparse, shutil, glob, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl4_eval import proxy
import pandas as pd
A5 = P('out', 'tmpl5', 'assets')


def vkind5():
    m = json.load(open(os.path.join(A5, 'variants_meta.json')))['meta']
    ks = {'oa': 0, 'home': 1, 'fd': 2, 'bd': 3, 'oacf': 4, 'homecf': 5, 'homef': 6}
    k = np.zeros(max(x['vid'] for x in m) + 1, np.int64)
    for x in m: k[x['vid']] = ks[x['kind']]
    return k


def feats5(split, lam, vpen, erase='new', nonew=False, edge=-1, ew=1.0):
    vk = vkind5(); vp = np.asarray(vpen, np.float32); D = {}
    for f in sorted(glob.glob(P('out', 'tmpl5', f'{split}_[0-9][0-9][0-9].npz'))):
        z = np.load(f); s = z['ll'] + lam * (z['erase5'] if erase == 'new' else z['erase']) - vp[vk[z['S'][:, 0].astype(np.int64)]]
        if edge >= 0: s = s + ew * z['edge'][:, edge]
        if nonew: s = np.where(z['src'] == 1, -1e18, s)
        key = z['img'].astype(np.int64) * 2000 + z['cls']; o = np.lexsort((-s, key)); key, s2 = key[o], s[o]
        first = np.r_[True, key[1:] != key[:-1]]
        for kk, sv in zip(key[first], s2[first]):
            im = int(z['ix'][kk // 2000]); D.setdefault(im, {})[int(kk % 2000)] = sv
    return {im: (np.array(list(e.keys())), np.array(list(e.values()), np.float64)) for im, e in D.items()}


def build5(split, d, beta, clip, Fd, thr=0.99):
    I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
    IR = I.copy(); LR = L.copy().astype(np.float32); need = np.where(np.exp(L[:, 0]) < thr)[0]
    miss = [i for i in need if int(i) not in Fd]; assert not miss, f'{split}: {len(miss)} not scored'
    for im in need:
        c, s = Fd[int(im)]
        r = rerank(L[im], I[im], c, beta * np.maximum(s - s.max(), -clip)); o = np.argsort(-r)
        IR[im] = I[im][o]; LR[im] = r[o]
    return IR, LR


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--beta', type=float, default=0.35); ap.add_argument('--clip', type=float, default=8.0)
    ap.add_argument('--lam', type=float, default=0.9); ap.add_argument('--vpen', default='0,0,2,2'); ap.add_argument('--newpen', default='0,0,0')
    ap.add_argument('--erase', default='new', choices=['new', 'old']); ap.add_argument('--nonew', action='store_true')
    ap.add_argument('--edge', type=int, default=-1, help='index into kap (.25,.4,.55) of the edge-jitter correction; -1 none')
    ap.add_argument('--held_only', action='store_true'); ap.add_argument('--eval', action='store_true')
    g = ap.parse_args(); d = pooled()
    vp = [float(v) for v in g.vpen.split(',')] + [float(v) for v in g.newpen.split(',')]
    for split in ['held', 'test']:
        tag = 'unl' if split == 'held' else 'test'
        if split == 'test' and (g.held_only or g.eval):
            if g.eval: break
            for ext in ['_top32.npz', '_names.csv']: shutil.copy(P('probs', f'tmpl4_test{ext}'), P('probs', f'{g.tag}_test{ext}'))
            print('test: copied tmpl4 test source (screening)'); continue
        Fd = feats5(split, g.lam, vp, g.erase, g.nonew, g.edge); IR, LR = build5(split, d, g.beta, g.clip, Fd)
        if split == 'held': print('held proxy:', proxy(d, IR, LR), flush=True)
        if g.eval: continue
        names = d['hn'] if split == 'held' else d['tn']
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        print(split, 'written')
