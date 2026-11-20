"""tmpl7: tmpl6-format source builder with an optional post-hoc parameter prior on each start's fitted params.
Score per start s = ll + lam*erase - vpen[kind] - pen(params), pen from --pen 'name=val,...':
  b0,ab  : ab/2 * relu(blur - b0)^2           (one-sided blur prior)
  bl,al  : al/2 * relu(bl - blur)^2           (low-side blur prior)
  as_    : as_/2 * shear^2                    (extra shear prior on top of the WIDE one)
  aa     : aa/2 * log(aniso)^2
  ae     : ae * log(eps/0.01) (eps prior)
Reads out/<root>/<cfg>/<split>_*.npz (root tmpl6 or tmpl7).
  python tmpl7_eval.py --root tmpl6 --cfg a2 --pen b0=0.9,ab=10 --eval
  python tmpl7_eval.py --root tmpl7 --cfg bp --tag tmpl7 --lam 1.2 --beta 0.45 --clip 7 [--held_only]
--held_only copies the tmpl6 test source (screening)."""
import os, sys, argparse, shutil, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
from tmpl4_eval import proxy
from tmpl5_eval import vkind5, build5
import pandas as pd


def parse_pen(s):
    o = dict(b0=9.0, ab=0.0, bl=0.0, al=0.0, as_=0.0, aa=0.0, ae=0.0, ssw=0.0, ssp=0.78, ssa=0.3, gp=0.0, gt=1.0, gc=127.0)
    for kv in filter(None, (s or '').split(',')):
        k, v = kv.split('='); o[k] = float(v)
    return o


def penfun(z, o):
    p = 0.5 * o['ab'] * np.maximum(z['blur'] - o['b0'], 0) ** 2 + 0.5 * o['al'] * np.maximum(o['bl'] - z['blur'], 0) ** 2
    p = p + 0.5 * o['as_'] * z['shear'] ** 2 + 0.5 * o['aa'] * np.log(z['aniso']) ** 2
    if o['ae']: p = p + o['ae'] * np.log(np.maximum(z['eps'], 1e-4) / 0.01)
    if o['ssw']:   # spike-and-slab shear prior (generator: shear = 0 w.p. ssp, else U(+-ssa)); spike = N(0, ssw), zero at shear 0
        lp = lambda v: np.logaddexp(np.log(o['ssp']) - 0.5 * (v / o['ssw']) ** 2 - np.log(o['ssw'] * 2.5066), np.log((1 - o['ssp']) / (2 * o['ssa'])))
        p = p - (lp(z['shear']) - lp(0.0))
    if o['gp']: p = p - o['gp'] * genprior(z, o['gt'], int(o['gc']))
    return p


def _lsu(v, lo, hi, tau):
    """log density of U(lo, hi) convolved with N(0, tau)."""
    from scipy.special import log_ndtr
    return np.logaddexp(log_ndtr((hi - v) / tau), log_ndtr((hi - v) / tau)) * 0 + np.log(np.maximum(
        np.exp(log_ndtr((hi - v) / tau)) - np.exp(log_ndtr((lo - v) / tau)), 1e-12)) - np.log(hi - lo)


def genprior(z, tsc=1.0, gc=127):
    """log p(fitted pose | gen_model tier mixture) (estimation noise tau per param, times tsc); relative to its max over a typical point."""
    import gen_model as gm
    out = []
    for t in gm.TIERS:
        c = [_lsu(np.abs(z['ang']), 0, t['deg'], 3 * tsc), _lsu(z['scale'], *t['scale'], 0.03 * tsc),
             _lsu(z['tx'], -t['trans'], t['trans'], 0.4 * tsc) + _lsu(z['ty'], -t['trans'], t['trans'], 0.4 * tsc),
             _lsu(z['blur'], *t['blur'], 0.08 * tsc), _lsu(z['sig'], *t['sigma'], 1.0 * tsc),
             np.logaddexp(np.log(1 - t['p_shear']) - 0.5 * (z['shear'] / (0.02 * tsc)) ** 2 - np.log(0.02 * tsc * 2.5066),
                          np.log(t['p_shear']) + _lsu(z['shear'], -t['shear'], t['shear'], 0.02 * tsc)),
             -0.5 * (np.log(z['aniso']) / (t['aniso'] / 1.732)) ** 2 - np.log(t['aniso'] / 1.732 * 2.5066)]
        l = np.log(t['p']) + sum(ci for k, ci in enumerate(c) if gc >> k & 1)
        out.append(l)
    return np.logaddexp.reduce(np.stack(out), 0)


def feats7(split, root, cfg, lam, vpen, pen=None):
    vk = vkind5(); vp = np.asarray(vpen, np.float32); D = {}; o = parse_pen(pen)
    fs = sorted(glob.glob(P('out', root, cfg, f'{split}_[0-9][0-9][0-9].npz')))
    n5 = len(glob.glob(P('out', 'tmpl5', f'{split}_[0-9][0-9][0-9].npz'))); assert len(fs) == n5, f'{cfg} {split}: {len(fs)}/{n5} chunks'
    for f in fs:
        z = np.load(f); s = z['ll'] + lam * z['erase'] - vp[vk[z['S'][:, 0].astype(np.int64)]] - penfun(z, o)
        key = z['img'].astype(np.int64) * 2000 + z['cls']; od = np.lexsort((-s, key)); key, s2 = key[od], s[od]
        first = np.r_[True, key[1:] != key[:-1]]
        for kk, sv in zip(key[first], s2[first]):
            im = int(z['ix'][kk // 2000]); D.setdefault(im, {})[int(kk % 2000)] = sv
        # image-level fitted params of the best start overall (for per-image template weight)
        ki = z['img'].astype(np.int64); o2 = np.lexsort((-s, ki)); f2 = o2[np.r_[True, ki[o2][1:] != ki[o2][:-1]]]
        for j in f2: IMP[int(z['ix'][ki[j]])] = (float(z['blur'][j]), float(z['sig'][j]), float(abs(z['ang'][j])))
    return {im: (np.array(list(e.keys())), np.array(list(e.values()), np.float64)) for im, e in D.items()}


IMP = {}


def build7(split, d, beta, clip, Fd, bt=9.0, bf=1.0, thr=0.99, bk=0.0):
    """build5 with the template weight beta * (bf if best-start blur > bt else 1), or beta / (1 + bk relu(blur - bt)) if bk > 0."""
    if bf == 1.0 and bk == 0: return build5(split, d, beta, clip, Fd, thr)
    I, L = (d['Ih'], d['Lh']) if split == 'held' else (d['It'], d['Lt'])
    IR = I.copy(); LR = L.copy().astype(np.float32); need = np.where(np.exp(L[:, 0]) < thr)[0]
    for im in need:
        c, s = Fd[int(im)]; bb = IMP[int(im)][0]
        b = beta * (1.0 / (1.0 + bk * max(bb - bt, 0.0)) if bk > 0 else (bf if bb > bt else 1.0))
        r = rerank(L[im], I[im], c, b * np.maximum(s - s.max(), -clip)); o = np.argsort(-r)
        IR[im] = I[im][o]; LR[im] = r[o]
    return IR, LR


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='tmpl7'); ap.add_argument('--cfg', default='bp'); ap.add_argument('--tag', default=None)
    ap.add_argument('--beta', type=float, default=0.45); ap.add_argument('--clip', type=float, default=7.0)
    ap.add_argument('--lam', type=float, default=1.2); ap.add_argument('--vpen', default='0,0,2,2'); ap.add_argument('--newpen', default='0,0,0')
    ap.add_argument('--pen', default=''); ap.add_argument('--bt', type=float, default=9.0); ap.add_argument('--bf', type=float, default=1.0); ap.add_argument('--bk', type=float, default=0.0); ap.add_argument('--pens', default=None, help="';'-separated list of --pen specs (eval grid)")
    ap.add_argument('--grid', action='store_true'); ap.add_argument('--held_only', action='store_true'); ap.add_argument('--eval', action='store_true')
    g = ap.parse_args(); d = pooled()
    vp = [float(v) for v in g.vpen.split(',')] + [float(v) for v in g.newpen.split(',')]
    if g.pens is not None:
        for pen in g.pens.split(';'):
            Fd = feats7('held', g.root, g.cfg, g.lam, vp, pen); IR, LR = build7('held', d, g.beta, g.clip, Fd, g.bt, g.bf, bk=g.bk)
            print(f'pen [{pen}]:', proxy(d, IR, LR), flush=True)
        raise SystemExit
    if g.grid:
        for lam in (1.0, 1.2, 1.4):
            Fd = feats7('held', g.root, g.cfg, lam, vp, g.pen)
            for beta in (0.35, 0.45, 0.55):
                for clip in (6.0, 7.0, 8.0):
                    IR, LR = build5('held', d, beta, clip, Fd); print(f'lam {lam} beta {beta} clip {clip}:', proxy(d, IR, LR), flush=True)
        raise SystemExit
    for split in ['held', 'test']:
        tag = 'unl' if split == 'held' else 'test'
        if split == 'test' and (g.held_only or g.eval):
            if g.eval: break
            for ext in ['_top32.npz', '_names.csv']: shutil.copy(P('probs', f'tmpl6_test{ext}'), P('probs', f'{g.tag}_test{ext}'))
            print('test: copied tmpl6 test source (screening)'); continue
        Fd = feats7(split, g.root, g.cfg, g.lam, vp, g.pen); IR, LR = build7(split, d, g.beta, g.clip, Fd, g.bt, g.bf, bk=g.bk)
        if split == 'held': print('held proxy:', proxy(d, IR, LR), flush=True)
        if g.eval: continue
        names = d['hn'] if split == 'held' else d['tn']
        np.savez_compressed(P('probs', f'{g.tag}_{tag}_top32.npz'), idx=IR.astype(np.int16), logp=LR.astype(np.float32))
        pd.DataFrame({'image': names}).to_csv(P('probs', f'{g.tag}_{tag}_names.csv'), index=False)
        print(split, 'written')
