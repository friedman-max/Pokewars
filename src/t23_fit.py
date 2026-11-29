"""t23: fit generator-model parameters on labeled rows. python -I src/t23_fit.py --fix '{...}' --free P,q,..."""
import sys, os, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_sim import *
from scipy.optimize import minimize
ap = argparse.ArgumentParser(); ap.add_argument('--fix', default='{}'); ap.add_argument('--free', default='')
ap.add_argument('--sub', type=int, default=0); ap.add_argument('--iters', type=int, default=300)
g = ap.parse_args()
a, b, y = labeled()
if g.sub: r = np.random.RandomState(1).permutation(len(a))[:g.sub]; a, b, y = a[r], b[r], y[r]
fix = json.loads(g.fix); free = [f for f in g.free.split(',') if f]
x0 = np.array([fix.get(k, DEF[k]) for k in free], float)
LOGP = {'P', 'L', 'stab', 'se', 'nve', 'h1', 'h2', 'm'}
def unpack(x):
    pr = dict(fix)
    for k, v in zip(free, x): pr[k] = float(np.exp(v)) if k in LOGP else float(v)
    return pr
def tox(v, k): return np.log(v) if k in LOGP else v
best = [1e9, None]
def f(x):
    pr = unpack(x)
    for k in ('q', 'c', 'im', 'r0'):
        if k in pr and not (0 <= pr[k] <= 1): return 1e9
    p = model_p(a, b, pr); r = np.sqrt(np.mean((p - y) ** 2)) * 10
    if r < best[0]: best[0] = r; best[1] = pr; print('%.4f' % r, {k: round(pr[k], 4) for k in free}, flush=True)
    return r
p0 = model_p(a, b, fix); rep('start', p0, y)
if free:
    xs = np.array([tox(v, k) for v, k in zip(x0, free)])
    simplex = [xs] + [xs + np.eye(len(xs))[i] * (0.1 if free[i] in LOGP else 0.05) for i in range(len(xs))]
    res = minimize(f, xs, method='Nelder-Mead', options=dict(maxfev=g.iters, initial_simplex=np.array(simplex), xatol=1e-3, fatol=1e-4))
    pr = best[1]; p = model_p(a, b, pr); rep('final', p, y); print('FINAL', json.dumps({**pr}), flush=True)
