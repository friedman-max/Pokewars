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
CFGS = json.loads(os.environ.get('CFGS', '__CFGS__'))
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
