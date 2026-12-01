"""t30: held check vs tmpl29 (t29_comb held env: tmpl20 posteriors, a_h a_x 0.8, T_s 1, ks 8, a_u 1, T 1).
Each --cfg is  name;Mh=f1+f2+...;unl=FILE;ufloor=c;Tu=t;ku=k  (any field optional; Mh files are averaged).
Default (= tmpl29): Mh out/t25/nh_h10_M.npy, unl out/pseudo3/v3_noheld_top.npz, ufloor 4, Tu 1, ku 8.
dSSE is vs out/t30/p29_held.npy (tmpl29 held predictions, written on first run) and optionally vs --ref NAME (a cfg in the same call).
Usage (src/): python -I t30_eval.py --cfg "a;Mh=../out/t23/cpu/nh_h5_s1_M.npy" --cfg "b;Mh=..." [--ref a]"""
import os
for v in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']: os.environ.setdefault(v, '4')
import sys, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
from softmask import base_mask, unl_logw
import t29_comb as C

OUT = P('out', 't30'); os.makedirs(OUT, exist_ok=True)
DEF = dict(Mh=P('out', 't25', 'nh_h10_M.npy'), unl=P('out', 'pseudo3', 'v3_noheld_top.npz'), ufloor='4', Tu='1', ku='8', ptag='tmpl20')
_cache = {}


def parse(s):
    f = s.split(';'); d = dict(DEF); d['name'] = f[0]
    for x in f[1:]:
        k, v = x.split('=', 1); d[k] = v
    return d


def get_M(spec):
    if spec not in _cache: _cache[spec] = np.mean([np.load(f).astype(np.float64) for f in spec.split('+')], 0)
    return _cache[spec]


class Env2(C.Env):
    """t29 Env + sfloor (floor of the in-set exclusion log-weight, own row removed) + lfloor (labeled-pair duplicates
    get log-weight -lfloor instead of -inf; order-forbidden pairs stay -inf)."""
    sfloor = None

    def pred(self, ex, T=1.0, chunk=4000):
        Wf, lw_set, Pself, a_h, ks = ex; M = self.M
        L = C.lognorm(self.L) / T; q = np.exp(L - L.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
        a, b = self.pairs[:, 0], self.pairs[:, 1]; n = len(a); out = np.zeros(n)
        for s in range(0, n, chunk):
            sa, sb = a[s:s+chunk], b[s:s+chunk]; i1, i2 = self.I[sa], self.I[sb]
            lw = lw_set[i1[:, :, None], i2[:, None, :]].copy()
            if Pself is not None: lw[:, :ks, :ks] -= a_h * np.log(np.clip(1 - Pself[s:s+chunk], 1e-6, 1))
            if self.sfloor is not None: lw = np.maximum(lw, -self.sfloor)
            w = Wf[i1[:, :, None], i2[:, None, :]] * np.exp(lw) * q[sa][:, :, None] * q[sb][:, None, :]
            w /= np.maximum(w.sum((1, 2), keepdims=True), 1e-300)
            out[s:s+chunk] = (w * M[i1[:, :, None], i2[:, None, :]]).sum((1, 2))
        return np.clip(out, 0, 10)


def run(env, d, base):
    key = ('unl', d['unl'], d['Tu'], d['ku'], d.get('uclip', '1e-6'))
    if key not in _cache:
        import softmask as SM
        clip = float(d.get('uclip', '1e-6')); old = SM.accum_logw.__defaults__
        SM.accum_logw.__defaults__ = (clip,)
        try: _cache[key] = unl_logw(d['unl'], base, True, k=int(d['ku']), T=float(d['Tu']))
        finally: SM.accum_logw.__defaults__ = old
    env.unl = _cache[key]
    if d.get('usoft', 'none') != 'none':    # smooth floor: log(exp(S) + exp(-c))
        c = float(d['usoft']); env.unl = np.logaddexp(env.unl, -c) - np.log1p(np.exp(-c))
    env.M = get_M(d['Mh'])
    env.ufloor = None if d['ufloor'] in ('', 'none') else float(d['ufloor'])
    env.sfloor = None if d.get('sfloor', 'none') == 'none' else float(d['sfloor'])
    lf = d.get('lfloor', 'none'); tri = np.triu(np.ones(base.shape, bool), 1)
    env.lbase = np.where(base, 0.0, -np.inf) if lf == 'none' else np.where(base, 0.0, np.where(tri, -float(lf), -np.inf))
    env.base = base if lf == 'none' else tri
    return env.pred(env.excl(0.8, 0.8, 1.0, 8, 1.0))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--cfg', action='append', default=[]); ap.add_argument('--ref', default=None)
    ap.add_argument('--ptag', default='tmpl20'); ap.add_argument('--save', default='', help='save preds of cfg NAME to out/t30/NAME_held.npy (comma list)')
    g = ap.parse_args()
    env = C.held_env(g.ptag, DEF['Mh']); env.__class__ = Env2; y = env.y; base = base_mask()
    f29 = os.path.join(OUT, 'p29_held.npy')
    if not os.path.exists(f29): np.save(f29, run(env, parse('tmpl29'), base))
    p29 = np.load(f29); e29 = (p29 - y) ** 2
    print(f'tmpl29 reference: held {C.hs(e29)}', flush=True)
    E = {}
    for s in g.cfg:
        d = parse(s); t0 = time.time(); p = run(env, d, base); e = (p - y) ** 2; E[d['name']] = e
        extra = f' | vs {g.ref}: {C.dss(e, E[g.ref])}' if g.ref and g.ref in E and g.ref != d['name'] else ''
        print(f"{d['name']}: held {C.hs(e)} vs tmpl29 {C.dss(e, e29)}{extra} [{time.time() - t0:.0f}s]", flush=True)
        if d['name'] in g.save.split(','): np.save(os.path.join(OUT, d['name'] + '_held.npy'), p)
    print('T30_DONE')
