LIB_SRC = '"""t28 specialist library (no repo imports; inlined into kaggle/spec28/kernel.py by kaggle/spec28/build.sh):\ncalibrated synthetic generator restricted to a class subset, small CNN, flip-TTA scoring."""\nimport math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F\n\n\n# ---------------- generator (= kaggle/cnn20/kernel.py Gen, restricted to a class subset, uniform over classes) ----------------\nclass Gen:\n    def __init__(s, masks_u8, gen_npz, cls, dev=\'cpu\'):\n        z = np.load(gen_npz); s.dev = dev\n        vc = z[\'vc\'].astype(np.int64); vv = z[\'vv\'].astype(np.int64); vw = z[\'vw\'].astype(np.float64)\n        pos = {c: i for i, c in enumerate(cls)}; m = np.isin(vc, cls); vc, vv, vw = vc[m], vv[m], vw[m]\n        for c in cls: vw[vc == c] /= vw[vc == c].sum()          # P(variant | class), classes uniform\n        s.st = torch.tensor(z[\'style\'], device=dev)\n        s.vc = torch.tensor([pos[c] for c in vc], device=dev); uv, inv = np.unique(vv, return_inverse=True)\n        s.vv = torch.tensor(inv, device=dev); s.vw = torch.tensor(vw / vw.sum(), device=dev, dtype=torch.float32)\n        s.M = torch.as_tensor(masks_u8[uv]).to(dev); s.kk = torch.arange(-6, 7, device=dev).float(); s.gi = torch.arange(32, device=dev)\n\n    @torch.no_grad()\n    def __call__(s, B, ret_style=False):\n        dev = s.dev; R = lambda *a: torch.rand(*(a or (B,)), device=dev); N = lambda *a: torch.randn(*(a or (B,)), device=dev)\n        e = torch.multinomial(s.vw, B, replacement=True); y = s.vc[e]; vi = s.vv[e]\n        p = s.st[torch.randint(0, len(s.st), (B,), device=dev)]\n        fl = torch.where(R() < .5, -1., 1.)\n        ang = (p[:, 1] * torch.where(R() < .5, -1., 1.) + 3 * N()) * math.pi / 180\n        sc = p[:, 2] * torch.exp(0.03 * N()); an = p[:, 3] * torch.exp(0.02 * N()); sh = p[:, 4] * torch.where(R() < .5, -1., 1.)\n        tx = (p[:, 5] + 0.7 * N()) * torch.where(R() < .5, -1., 1.); ty = p[:, 6] + 0.7 * N()\n        bl = (p[:, 7] * torch.exp(0.08 * N())).clamp(0.2, 2.0)\n        fg = p[:, 8] + 5 * N(); bg = (p[:, 9] + 4 * N()).clamp(max=254); sig = (p[:, 10] * torch.exp(0.08 * N())).clamp(4, 60)\n        sp = (p[:, 12] * torch.exp(0.15 * N())).clamp(0, 0.06)\n        c, sn = torch.cos(ang), torch.sin(ang); sx, sy = sc * an * fl, sc / an\n        a11 = c * sx; a12 = c * sh * sy - sn * sy; a21 = sn * sx; a22 = sn * sh * sy + c * sy\n        det = a11 * a22 - a12 * a21; i11, i12, i21, i22 = a22 / det, -a12 / det, -a21 / det, a11 / det\n        tnx, tny = tx * 2 / 32, ty * 2 / 32\n        th = torch.stack([torch.stack([i11, i12, -(i11 * tnx + i12 * tny)], 1), torch.stack([i21, i22, -(i21 * tnx + i22 * tny)], 1)], 1)\n        mk = s.M[vi].float()[:, None] / 255\n        m = F.grid_sample(mk, F.affine_grid(th, (B, 1, 32, 32), align_corners=False), align_corners=False)\n        k1 = torch.exp(-s.kk[None] ** 2 / (2 * bl[:, None] ** 2)); k1 = k1 / k1.sum(1, keepdim=True)\n        m = F.pad(m.view(1, B, 32, 32), (6,) * 4, mode=\'replicate\')\n        m = F.conv2d(m, k1[:, None, None, :], groups=B); m = F.conv2d(m, k1[:, None, :, None], groups=B).view(B, 32, 32)\n        mu = bg[:, None, None] + (fg - bg)[:, None, None] * m\n        pd_ = F.pad(mu[:, None], (1, 1, 1, 1), mode=\'replicate\')[:, 0]\n        g2 = ((pd_[:, 1:-1, 2:] - pd_[:, 1:-1, :-2]) / 2) ** 2 + ((pd_[:, 2:, 1:-1] - pd_[:, :-2, 1:-1]) / 2) ** 2\n        sd = torch.sqrt(sig[:, None, None] ** 2 + 0.0625 * g2)\n        er = torch.zeros(B, 32, 32, dtype=torch.bool, device=dev); on = R() < 0.9\n        for k in range(2):\n            h = torch.randint(2, 10, (B,), device=dev); w = torch.randint(2, 10, (B,), device=dev)\n            t0 = (R() * (33 - h)).long(); l0 = (R() * (33 - w)).long()\n            rr = ((s.gi[None] >= t0[:, None]) & (s.gi[None] < (t0 + h)[:, None]))[:, :, None] & ((s.gi[None] >= l0[:, None]) & (s.gi[None] < (l0 + w)[:, None]))[:, None, :]\n            er |= rr & on[:, None, None]; on = on & (R() < 0.5)\n        mu = torch.where(er, bg[:, None, None], mu); sd = torch.where(er, sig[:, None, None].expand_as(sd), sd)\n        x = (mu + sd * N(B, 32, 32)).round().clamp(0, 255)\n        u = R(B, 32, 32) < sp[:, None, None]\n        x = torch.where(u, torch.where(R(B, 32, 32) < .5, torch.full_like(x, 245.), torch.full_like(x, 25.)), x)\n        return x, y\n\n\n# ---------------- net ----------------\ndef cbr(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, 1, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))\n\n\nclass Net(nn.Module):\n    def __init__(s, nc, w=32):\n        super().__init__()\n        s.f = nn.Sequential(cbr(1, w), cbr(w, w), nn.MaxPool2d(2), cbr(w, 2 * w), cbr(2 * w, 2 * w), nn.MaxPool2d(2),\n                            cbr(2 * w, 4 * w), cbr(4 * w, 4 * w), nn.MaxPool2d(2), cbr(4 * w, 8 * w))\n        s.fc = nn.Linear(8 * w, nc)\n    def forward(s, x): return s.fc(F.adaptive_avg_pool2d(s.f(x), 1).flatten(1))\n\n\ndef norm(x): return ((x.float() / 255. - 0.7) / 0.25)[:, None]\n\n\ndef tta(net, X, bs=2048, dev=\'cpu\'):\n    """horizontal-flip TTA (the generator flips; rotations stay within +-90, so no rot90 views): mean log-softmax."""\n    net.eval(); out = []\n    with torch.no_grad():\n        for k in range(0, len(X), bs):\n            x = norm(torch.as_tensor(np.asarray(X[k:k + bs])).to(dev)).contiguous(memory_format=torch.channels_last)\n            acc = net(x).float().log_softmax(1) + net(torch.flip(x, [3])).float().log_softmax(1)\n            out.append((acc / 2).cpu().numpy())\n    net.train(); return np.concatenate(out)\n\n\n'
# Pokewars t28 look-alike specialist kernel: one CNN over a class subset C trained on unlimited synthetic images
# (calibrated t20 generator; src/t28_lib.py inlined as LIB_SRC), optionally mixed with real labeled images of one fold.
# Input dataset pokewars-t28-spec (kaggle/spec28_ds from `python -I src/t28_spec.py pack`): spec.npz, gen_sub.npz.
# CFGS (json list) -> one process per config, round-robin over GPUs; each writes <tag>_scores.npz (log-softmax over C for
# labeled / selected held / selected test images), <tag>.pt, <tag>.log.   SMOKE=1: CPU, tiny.
import os, sys, json, time, glob, types, math
import numpy as np, torch, torch.nn.functional as F
import torch.multiprocessing as mp
L = types.ModuleType('t28_lib'); exec(LIB_SRC, L.__dict__)  # noqa: F821
SMOKE = os.environ.get('SMOKE', '0') == '1'
CFGS = json.loads(os.environ.get('CFGS', '[{"tag":"A","w":64,"seed":0,"sec":2100},{"tag":"B","w":64,"seed":1,"sec":2100,"real":0.25,"trainfold":1},{"tag":"C","w":64,"seed":2,"sec":2100,"real":0.25,"trainfold":0},{"tag":"D","w":64,"seed":3,"sec":2100}]'))
OUTD = os.environ.get('OUTD', '/kaggle/working' if os.path.exists('/kaggle/working') else 'spec_out')


def ds(f):
    for p in glob.glob('/kaggle/input/**/' + f, recursive=True): return p
    return os.path.join(os.environ.get('DS', 'kaggle/spec28_ds'), f)


def run(cfg, gi):
    tag = cfg['tag']; logf = open(os.path.join(OUTD, f'{tag}.log'), 'w')
    def log(*a):
        s = time.strftime('%H:%M:%S') + ' ' + ' '.join(map(str, a)); print(s, flush=True); logf.write(s + '\n'); logf.flush()
    dev = f'cuda:{gi}' if torch.cuda.is_available() else 'cpu'
    if dev != 'cpu': torch.cuda.set_device(gi)
    torch.manual_seed(cfg.get('seed', 0)); np.random.seed(cfg.get('seed', 0))
    z = np.load(ds('spec.npz')); cls = [int(c) for c in z['cls']]; K = len(cls)
    gz = np.load(ds('gen_sub.npz')); gen = L.Gen(gz['masks'], ds('gen_sub.npz'), cls, dev)
    net = L.Net(K, cfg.get('w', 64)).to(dev).to(memory_format=torch.channels_last)
    bs = cfg.get('bs', 512); lr0 = cfg.get('lr', 2e-3); budget = cfg.get('sec', 2700) if not SMOKE else 20
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=cfg.get('wd', 5e-4)); scaler = torch.amp.GradScaler(enabled=dev != 'cpu')
    fr = cfg.get('real', 0.0); tf = cfg.get('trainfold', -1)
    if fr > 0:
        m = z['fold'] == tf; Xr = torch.tensor(z['Xl'][m], device=dev); yr = torch.tensor(z['yl'][m].astype(np.int64), device=dev)
        log('real train images', len(yr))
    nr = int(round(bs * fr)); t0 = time.time(); it = 0; run_l = 0.
    while True:
        f = (time.time() - t0) / budget
        if f >= 1: break
        lr = lr0 * 0.5 * (1 + math.cos(math.pi * f)) * min(1, (it + 1) / 300)
        for q in opt.param_groups: q['lr'] = lr
        x, y = gen(bs - nr)
        if nr:
            j = torch.randint(0, len(yr), (nr,), device=dev); xr = Xr[j].float()
            fl = torch.rand(nr, device=dev) < .5; xr = torch.where(fl[:, None, None], torch.flip(xr, [2]), xr)
            x = torch.cat([x, xr]); y = torch.cat([y, yr[j]])
        x = L.norm(x).contiguous(memory_format=torch.channels_last)
        with torch.autocast('cuda', dtype=torch.float16, enabled=dev != 'cpu'):
            loss = F.cross_entropy(net(x).float(), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        run_l = 0.99 * run_l + 0.01 * loss.item(); it += 1
        if it % 2000 == 0: log(f'{tag} it {it} loss {run_l / (1 - 0.99 ** it):.4f} lr {lr:.2e} f {f:.3f}')
        if SMOKE and it >= 5: break
    log(f'{tag} trained {it} steps x {bs} in {time.time() - t0:.0f}s'); torch.save(net.state_dict(), os.path.join(OUTD, f'{tag}.pt'))
    # synthetic val accuracy (fresh samples)
    torch.manual_seed(12345); acc = []; 
    for _ in range(4 if not SMOKE else 1):
        xs, ys = gen(2048); lp = L.tta(net, xs.to(torch.uint8).cpu().numpy(), dev=dev); acc.append((lp.argmax(1) == ys.cpu().numpy()).mean())
    out = dict(lab=L.tta(net, z['Xl'], dev=dev), held=L.tta(net, z['Xh'], dev=dev), test=L.tta(net, z['Xt'], dev=dev),
               synacc=float(np.mean(acc)), trainfold=tf, steps=it)
    np.savez(os.path.join(OUTD, f'{tag}_scores.npz'), **out)
    vm = z['fold'] != tf; log(f'{tag} DONE synacc {out["synacc"]:.4f} real val acc {(out["lab"][vm].argmax(1) == z["yl"][vm]).mean():.4f}')


def lane(gi, cfgs):
    for c in cfgs: run(c, gi)


if __name__ == '__main__':
    os.makedirs(OUTD, exist_ok=True); ng = max(torch.cuda.device_count(), 1); print('gpus', torch.cuda.device_count(), 'cfgs', CFGS, flush=True)
    lanes = [[c for i, c in enumerate(CFGS) if i % ng == g] for g in range(ng)]
    if ng == 1: lane(0, lanes[0])
    else:
        ps = [mp.get_context('spawn').Process(target=lane, args=(g, lanes[g])) for g in range(ng)]
        [p.start() for p in ps]; [p.join() for p in ps]
    print('ALL DONE', flush=True)
