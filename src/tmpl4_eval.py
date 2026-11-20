"""Write the tmpl4 pooled-format source: tmpl3 template runs (base K8, k16/k16b, close-call extra x) merged per
(image, class) with the tmpl4 wide-shift re-fits (out/tmpl4/<split>y_*), score s = ll + lam*erase (max over starts),
template add beta*max(s - max s, -clip) on the pooled posterior for images with pooled top-1 < thr (= tmpl3 recipe
when no tmpl4 runs exist).
  python tmpl4_eval.py --tag tmpl4 [--beta 0.3 --clip 7 --lam 1.25] [--held_only (copy tmpl3 test)] [--eval]"""
import os, sys, argparse, shutil
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
import pandas as pd

DIRS3 = ('tmpl3', ('', 'k16', 'k16b', 'x'))


def build(split, d, beta, clip, lam, tags4, thr=0.99, vpen=None):
    I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
    Fd = feats(split, lam, dirs=(DIRS3, ('tmpl4', tuple(tags4))), vpen=vpen)
    IR = I.copy(); LR = L.copy().astype(np.float32); need = np.where(np.exp(L[:, 0]) < thr)[0]
    miss = [i for i in need if int(i) not in Fd]; assert not miss, f'{split}: {len(miss)} not scored'
    for im in need:
        c, Fm = Fd[int(im)]; s = Fm[:, 0]
        r = rerank(L[im], I[im], c, beta * np.maximum(s - s.max(), -clip)); o = np.argsort(-r)
        IR[im] = I[im][o]; LR[im] = r[o]
    return IR, LR


def proxy(d, IR, LR):
    tl, tc = truth_held(d['hn']); ok = (tc > 0.99) & (np.exp(d['Lh'][:, 0]) < 0.99); out = []
    for h in (0, 1):
        m = ok & (np.arange(len(ok)) % 2 == h); hit = IR[m] == tl[m, None]
        lp = np.maximum(np.where(hit, LR[m], -np.inf).max(1), -20)
        out.append(f'nll {-lp.sum():.1f} acc {(IR[m, 0] == tl[m]).mean():.4f} 1-p {(1 - np.exp(lp)).sum():.1f}')
    return ' | '.join(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True); ap.add_argument('--beta', type=float, default=0.3); ap.add_argument('--clip', type=float, default=7.0)
    ap.add_argument('--lam', type=float, default=1.25); ap.add_argument('--tags4', default='y', help="comma list of out/tmpl4 run tags ('' none)")
    ap.add_argument('--vpen', default=None, help='oa,home,fd,bd start penalties'); ap.add_argument('--held_only', action='store_true')
    ap.add_argument('--eval', action='store_true', help='print the held truth-proxy (scope, v3 conf > .99) and do not write')
    g = ap.parse_args(); d = pooled(); t4 = [t for t in g.tags4.split(',') if t]
    vp = [float(v) for v in g.vpen.split(',')] if g.vpen else None
    for split in ['held', 'test']:
        tag = 'unl' if split == 'held' else 'test'
        if split == 'test' and (g.held_only or g.eval):
            if g.eval: break
            for ext in ['_top32.npz', '_names.csv']: shutil.copy(P('probs', f'tmpl3_test{ext}'), P('probs', f'{g.tag}_test{ext}'))
            print('test: copied tmpl3 test source'); continue
        IR, LR = build(split, d, g.beta, g.clip, g.lam, t4, vpen=vp)
        if split == 'held': print('held proxy:', proxy(d, IR, LR), flush=True)
        if g.eval: continue
        names = d['hn'] if split == 'held' else d['tn']
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        print(split, 'written')
