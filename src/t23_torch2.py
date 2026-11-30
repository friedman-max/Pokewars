"""t23: differentiable generator model v2 with per-battle random stat offsets integrated by K Monte-Carlo draws
(reparameterised: offset_k = siv*U(0,1) + sev*U(0,1) per stat, scales learned), per-species fixed stat offsets (dst),
own-type moves (STAB) + typeless backup, best expected damage, hidden 5-class multiplier, nonparametric per-hit pmf X.
python -I src/t23_torch2.py --K 16 --steps 800 --out out/t23/v2a"""
import sys, os, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
import torch
ap = argparse.ArgumentParser()
ap.add_argument('--steps', type=int, default=800); ap.add_argument('--lr', type=float, default=0.02)
ap.add_argument('--K', type=int, default=16); ap.add_argument('--bs', type=int, default=6000)
ap.add_argument('--out', default=''); ap.add_argument('--init', default=''); ap.add_argument('--val', type=int, default=1)
ap.add_argument('--pst', type=float, default=0); ap.add_argument('--NX', type=int, default=64)
ap.add_argument('--threads', type=int, default=4); ap.add_argument('--siv', type=float, default=31); ap.add_argument('--sev', type=float, default=30)
ap.add_argument('--xfix', default=''); ap.add_argument('--sptau', type=float, default=0.5); ap.add_argument('--matout', default='')
ap.add_argument('--freeze', default=''); ap.add_argument('--hpr', type=int, default=1); ap.add_argument('--evsum', type=int, default=0)
g = ap.parse_args(); torch.set_num_threads(g.threads)
T = lambda v, dt=torch.float64: torch.tensor(np.asarray(v), dtype=dt)
STEP = 1 / 32; HMAX = 128; NG = int(HMAX / STEP) + 1; NMAX = 160; LF = 1 << int(np.ceil(np.log2(NG + g.NX + 2)))
a, b, y = labeled()
idx = np.random.RandomState(0).permutation(len(a)); va = idx[:15000]; tr = idx[15000:] if g.val else idx
St = T(S); t1t, t2t = T(t1, torch.long), T(t2, torch.long); Et = T(E); HIDt = T(HID, torch.long)
P = {}
def par(name, val, shape=()):
    P[name] = torch.nn.Parameter(torch.full(shape, float(val), dtype=torch.float64)); return P[name]
par('lP', np.log(30)); par('lstab', np.log(1.5)); par('lbk', np.log(0.66)); par('lh1', np.log(1.6)); par('lh2', np.log(1.6))
par('cs', 5.); par('ch', 110.); par('c2', 2.)
par('lsiv', np.log(max(g.siv, 1e-3))); par('lsev', np.log(max(g.sev, 1e-3)))
if g.pst: par('dst', 0., (N, 6))
xl = torch.full((g.NX + 1,), -8.0, dtype=torch.float64); xl[27:33] = 0.0
par('xl', 0., (g.NX + 1,)); P['xl'].data = xl
if g.xfix:   # fixed parametric X: "q,c,m,r0"
    q, c, m, r0 = [float(v) for v in g.xfix.split(',')]
    px = np.zeros(g.NX + 1); rolls = np.linspace(r0, 1, 16)
    for mult, pr in ((1.0, (1 - q) * (1 - c)), (m, (1 - q) * c)):
        for r in rolls:
            v = r * mult / STEP; i = int(np.floor(v)); f = v - i; px[i] += pr * (1 - f) / 16; px[i + 1] += pr * f / 16
    px[0] += q; P['xl'].data = T(np.log(px + 1e-30)); P['xl'].requires_grad_(False)
if g.init:
    z = torch.load(g.init)
    for k, v in z.items():
        if k in P and P[k].shape == v.shape and not (k == 'xl' and g.xfix): P[k].data = v.clone()
for k in g.freeze.split(','):
    if k in P: P[k].requires_grad_(False)

def gtab():
    px = torch.softmax(P['xl'], 0)
    fx = torch.fft.rfft(px, LF); cur = torch.zeros(NG, dtype=torch.float64); cur[0] = 1
    rows = [(torch.arange(NG) == 0).double()]
    for n in range(1, NMAX + 1):
        cur = torch.fft.irfft(torch.fft.rfft(cur, LF) * fx, LF)[:NG].clamp_min(0)
        rows.append(torch.cat([torch.ones(1, dtype=torch.float64), 1 - torch.cumsum(cur, 0)[:-1]]))
    return torch.stack(rows).clamp(0, 1)

def chart(k, z):
    return Et[k, t1t[z]] * torch.where(t2t[z] > 0, Et[k, t2t[z]], torch.ones_like(Et[k, t2t[z]]))

def stats_rows(x, gen):
    """[n,6] stats for species rows x with random per-battle offsets."""
    st = 2 * St[x] + P['cs']
    st = torch.cat([st[:, :1] - P['cs'] + P['ch'], st[:, 1:]], 1)
    if g.pst: st = st + P['dst'][x]
    U1 = torch.rand(len(x), 6, generator=gen, dtype=torch.float64); U2 = torch.rand(len(x), 6, generator=gen, dtype=torch.float64)
    if g.evsum:  # EV spread summing to a constant: Dirichlet-like normalised uniforms
        U2 = U2 / U2.sum(1, keepdim=True) * 6 / 2
    off = torch.exp(P['lsiv']) * U1 + torch.exp(P['lsev']) * U2
    if not g.hpr: off = torch.cat([torch.zeros(len(x), 1, dtype=torch.float64), off[:, 1:]], 1)
    return st + off

def dmg(x, z, sx, sz):
    Pw = torch.exp(P['lP']); stab = torch.exp(P['lstab']); cands = []
    for kt in (t1t[x], t2t[x]):
        e = chart(kt, z)
        for ai, di in ((1, 2), (3, 4)):
            d = (42 * Pw * sx[:, ai] / sz[:, di] / 50 + P['c2']) * stab * e
            cands.append(torch.where(kt > 0, d, torch.full_like(d, -1.0)))
    Pb = torch.exp(P['lbk']) * Pw
    for ai, di in ((1, 2), (3, 4)):
        cands.append(42 * Pb * sx[:, ai] / sz[:, di] / 50 + P['c2'])
    return torch.stack(cands, 1).max(1).values

def forward(ii, G, seed):
    gen = torch.Generator().manual_seed(seed)
    K = g.K; x0, z0 = T(a[ii], torch.long), T(b[ii], torch.long)
    x, z = x0.repeat(K), z0.repeat(K); n = len(x)
    sx, sz = stats_rows(x, gen), stats_rows(z, gen)
    dd = (HIDt[z] - HIDt[x]) % 5
    h1, h2 = torch.exp(P['lh1']), torch.exp(P['lh2'])
    hv = torch.stack([torch.ones((), dtype=torch.float64), h1, h2, 1 / h2, 1 / h1])[dd]
    da = dmg(x, z, sx, sz) * hv; db = dmg(z, x, sz, sx) / hv
    ha = sz[:, 0] / da.clamp_min(1e-6); hb = sx[:, 0] / db.clamp_min(1e-6)
    fi = torch.sigmoid((sx[:, 5] - sz[:, 5]) / g.sptau)
    def cdfN(h):
        xg = (h / STEP).clamp(0, NG - 1.001); i0 = xg.floor().long(); f = (xg - i0)[:, None]
        return G[:, i0].T * (1 - f) + G[:, i0 + 1].T * f
    Ca, Cb = cdfN(ha), cdfN(hb)
    pa = torch.diff(Ca, dim=1, prepend=torch.zeros(n, 1, dtype=torch.float64))
    Sge = 1 - torch.cat([torch.zeros(n, 1, dtype=torch.float64), Cb[:, :-1]], 1); Sgt = 1 - Cb
    w1 = (pa * Sge).sum(1); w0 = (pa * Sgt).sum(1)
    tail = (1 - Ca[:, -1]) * (1 - Cb[:, -1])
    p = (fi * w1 + (1 - fi) * w0 + 0.5 * tail)
    return p.view(K, -1).mean(0).clamp(1e-6, 1 - 1e-6)

Y = T(y)
params = [v for v in P.values() if v.requires_grad]
opt = torch.optim.Adam(params, lr=g.lr); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(g.steps, 1))
rng = np.random.RandomState(1); t0 = time.time()
def evaluate(ii, A_=None, B_=None):
    with torch.no_grad():
        G = gtab(); return np.concatenate([forward(ii[k:k + g.bs], G, 12345 + k).numpy() for k in range(0, len(ii), g.bs)])
for st in range(g.steps):
    bi = rng.choice(tr, g.bs, replace=False)
    G = gtab(); p = forward(bi, G, st); l = ((p - Y[bi]) ** 2).mean()
    if g.pst: l = l + g.pst * (P['dst'] ** 2).mean()
    opt.zero_grad(); l.backward(); opt.step(); sched.step()
    if st % 100 == 99 or st == g.steps - 1:
        pv = evaluate(va)
        print(st, 'loss %.5f' % l.item(), 'val %.4f' % (np.sqrt(np.mean((pv - y[va]) ** 2)) * 10), 'acc %.4f' % np.mean((pv > .5) == (y[va] > .5)),
              {k: round(float(torch.exp(P[k])) if k[0] == 'l' else float(P[k]), 3) for k in P if P[k].dim() == 0}, '%ds' % (time.time() - t0), flush=True)
with torch.no_grad():
    px = torch.softmax(P['xl'], 0).numpy()
    print('X pmf mass>3e-3:', {i: round(float(v), 3) for i, v in enumerate(px) if v > 3e-3}, 'mean', (px * np.arange(len(px)) * STEP).sum())
    if g.pst: dv = P['dst'].numpy(); print('dst sd', dv.std(0).round(2))
if g.out:
    torch.save({k: v.detach() for k, v in P.items()}, g.out + '.pt')
    pv = evaluate(np.arange(len(a))); np.save(g.out + '_lab.npy', pv); print('val rmse final %.4f' % (np.sqrt(np.mean((pv[va] - y[va]) ** 2)) * 10))
if g.matout:
    I, J = np.meshgrid(np.arange(N), np.arange(N), indexing='ij'); a, b = I.ravel(), J.ravel()
    np.save(g.matout, (evaluate(np.arange(N * N)) * 10).reshape(N, N).astype(np.float32)); print('saved matrix', g.matout)
