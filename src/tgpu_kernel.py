"""GPU template re-ranker kernel driver (Kaggle). kaggle/tgpu/build.sh inlines src/tgpu_lib.py into kaggle/tgpu/kernel.py.
Inputs: the private dataset built by src/tgpu_data.py (masks.npz, cls_var.json, held.npz, test.npz).
Jobs (JOBS, comma-separated, run in order; each writes /kaggle/working/<job id>.npz when done):
  prec:<split>:<cfg>:R:N:P                  = deep on prec_<split>.npz (t14 look-alike refit; cfg p2 = antialiased renderer)
  dense2:<split>:<cfg>:R:N:P                = same as deep on dense2_<split>.npz (t19 widened dense refit, src/t19_data.py)
  dense3:<split>:<cfg>:R:N:P                = same on dense3_<split>.npz (t26 tmpl20 low-p1 top-32 widening, src/t26_data.py)
  refit:<split>:<cfg>                       re-fit the tmpl5 starts (exactly what tmpl6_run / tmpl7_run do on CPU)
  big:<split>:<cfg>:K<k>:R<r>:P<per_var>    bigger search: candidates = pooled top-k classes; starts = coarse search
                                            (+-90 deg / 6, 12 scales, +-8 px / 2) top-r per (image, class) over all mask
                                            variants (per_var poses per variant) + the tmpl5 starts; all refit with cfg.
Rows are split across all visible GPUs (one thread per GPU). Output rows: img (into <split>.npz X), cls, S, src
(0/1 tmpl5 start, 2 new coarse start), ll, erase, fitted params.
SMOKE=1: local CPU run on a few images from kaggle/tgpu/ds."""
import os, sys, json, time, glob, types, math
import numpy as np, torch

SMOKE = os.environ.get('SMOKE', '0') == '1'
JOBS = os.environ.get('JOBS', '__JOBS__')
CHUNK = int(os.environ.get('CHUNK', '8192'))
OUTD = os.environ.get('OUTD', '/kaggle/working' if os.path.exists('/kaggle/working') else 'tgpu_out')
try:
    LIB_SRC  # noqa: F821  (defined when inlined by build.sh)
    G = types.ModuleType('tgpu_lib'); exec(LIB_SRC, G.__dict__)  # noqa: F821
except NameError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import tgpu_lib as G


def ds_dir():
    for f in glob.glob('/kaggle/input/**/cls_var.json', recursive=True): return os.path.dirname(f)
    return os.environ.get('DS', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kaggle', 'tgpu', 'ds'))


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def fit_rows(dev, X, img, S, M, cfg, chunk):
    """refine_t over rows in blocks, halving the chunk on CUDA OOM."""
    out_ll, out_p = [], []; i = 0; kw = G.CFG[cfg]
    while i < len(S):
        n = min(len(S) - i, chunk)
        try:
            ll, par = G.refine_t(X, img[i:i + n], S[i:i + n], M, dev, chunk=n, **kw)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache(); chunk //= 2; log(dev, 'OOM -> chunk', chunk); continue
        out_ll.append(ll); out_p.append(par); i += n
        if len(out_ll) % 5 == 0 or i == len(S): log(dev, f'{i}/{len(S)} rows')
    return np.concatenate(out_ll), {k: np.concatenate([p[k] for p in out_p]) for k in out_p[0]}


def worker(gi, ngpu, inp, outp, cfg, chunk):
    dev = f'cuda:{gi}' if ngpu > 0 else 'cpu'
    if ngpu > 0: torch.cuda.set_device(gi); torch.backends.cudnn.allow_tf32 = False; torch.backends.cuda.matmul.allow_tf32 = False
    z = np.load(inp); n = len(z['S']); a, b = n * gi // max(ngpu, 1), n * (gi + 1) // max(ngpu, 1)
    M = torch.tensor(np.load(os.path.join(ds_dir(), 'masks.npz'))['masks'], device=dev)
    X = torch.tensor(z['X'].astype(np.float32), device=dev)
    t0 = time.time(); ll, par = fit_rows(dev, X, z['img'][a:b], z['S'][a:b], M, cfg, chunk)
    np.savez(outp, ll=ll, **{k: v.astype(np.float32) for k, v in par.items()}, sec=time.time() - t0)


def run_fit(jid, X, img, cls, S, src, cfg, extra=None):
    ngpu = torch.cuda.device_count(); inp = os.path.join(OUTD, f'_{jid}_in.npz')
    np.savez(inp, X=X, img=img, S=S); t0 = time.time()
    parts = [os.path.join(OUTD, f'_{jid}_p{g}.npz') for g in range(max(ngpu, 1))]
    if ngpu > 1:
        import threading   # one thread per GPU (big chunks: GPU time per op >> python dispatch under the GIL)
        err = []
        def tw(g):
            try: worker(g, ngpu, inp, parts[g], cfg, CHUNK)
            except Exception as e: err.append(repr(e)); raise
        ts = [threading.Thread(target=tw, args=(g,)) for g in range(ngpu)]
        for t in ts: t.start()
        for t in ts: t.join()
        assert not err, err
    else: worker(0, ngpu, inp, parts[0], cfg, CHUNK if ngpu else int(os.environ.get('CPU_CHUNK', '1024')))
    sec = time.time() - t0; zs = [np.load(p) for p in parts]
    res = {k: np.concatenate([z[k] for z in zs]) for k in zs[0].files if k != 'sec'}
    np.savez(os.path.join(OUTD, f'{jid}.npz'), img=img, cls=cls, S=S, src=src, **res, sec=sec, **(extra or {}))
    for p in parts + [inp]: os.remove(p)
    log(f'JOB {jid}: {len(S)} fits {sec:.0f}s = {len(S) / sec:.0f} fits/s on {max(ngpu, 1)} x {torch.cuda.get_device_name(0) if ngpu else "cpu"}')


def load(split, nimg=None):
    z = np.load(os.path.join(ds_dir(), f'{split}.npz')); d = {k: z[k] for k in z.files}
    if nimg:
        m = d['img'] < nimg; d.update(X=d['X'][:nimg], cand=d['cand'][:nimg], img=d['img'][m], cls=d['cls'][m], S=d['S'][m], src=d['src'][m])
    return d


def big(d, cfg, K, R, P, dev, X1=0, O0=0, V1=0):
    """X1=1: coarse search only for candidate classes the tmpl5 starts do not cover; X1=2: only for the tmpl5 start pairs;
    O0: do not re-fit the tmpl5 starts; V1: coarse over the tmpl8/tmpl9 NEW mask variants only (cls_var_new.json; pairs of
    classes without new variants are dropped)."""
    cls_var = json.load(open(os.path.join(ds_dir(), 'cls_var_new.json' if V1 else 'cls_var.json')))
    old = set((d['img'].astype(np.int64) * 2000 + d['cls']).tolist()) if X1 else set()
    n = len(d['X'])
    if X1 == 2: pairs = np.array(sorted((k // 2000, k % 2000) for k in old), np.int64).reshape(-1, 2)
    else: pairs = np.array([(i, int(c)) for i in range(n) for c in d['cand'][i, :K] if c >= 0 and i * 2000 + int(c) not in old], np.int64).reshape(-1, 2)
    if V1: pairs = pairs[np.array([len(cls_var[int(c)]) > 0 for c in pairs[:, 1]], bool).reshape(-1)]
    t0 = time.time(); Xi = G.prep(d['X']); M = torch.tensor(np.load(os.path.join(ds_dir(), 'masks.npz'))['masks'], device=dev)
    co = G.Coarse(dev, half=dev != 'cpu'); rho, Sc = co(Xi, pairs, cls_var, M, R=R, per_var=P, bs=4096)
    del M; torch.cuda.empty_cache() if dev != 'cpu' else None
    img = np.repeat(pairs[:, 0], R); cls = np.repeat(pairs[:, 1], R); S = Sc.reshape(-1, 6)
    key = np.concatenate([img[:, None].astype(np.float64), S.astype(np.float64)], 1)
    _, u = np.unique(key, axis=0, return_index=True); u = np.sort(u)
    log(f'coarse {len(pairs)} pairs -> {len(u)} unique starts ({len(S)} with repeats) {time.time() - t0:.0f}s')
    if O0: d = dict(d, img=d['img'][:0], cls=d['cls'][:0], S=d['S'][:0], src=d['src'][:0])
    img = np.concatenate([d['img'], img[u]]); cls = np.concatenate([d['cls'], cls[u]]); S = np.concatenate([d['S'], S[u]])
    src = np.concatenate([d['src'], np.full(len(u), 2, np.int8)])
    return img, cls, S, src, time.time() - t0


def deep(d, split, R, N, P, dev, nimg=None, pre='deep'):
    """tmpl12 deep search on in-gap pairs (deep_<split>.npz from src/tmpl12_data.py): coarse top-R over ALL variants
    (cls_var + cls_var_new), minus starts already fitted, best N kept per pair (src 3); + explicit jitter starts (src 4)."""
    z = np.load(os.path.join(ds_dir(), f'{pre}_{split}.npz')); pairs = z['pairs'].astype(np.int64)
    ji, jc, jS = z['js_img'], z['js_cls'], z['js_S']; ei, eS = z['ex_img'], z['ex_S']
    if nimg:
        pairs = pairs[pairs[:, 0] < nimg]; m = ji < nimg; ji, jc, jS = ji[m], jc[m], jS[m]
    c0 = json.load(open(os.path.join(ds_dir(), 'cls_var.json'))); c1 = json.load(open(os.path.join(ds_dir(), 'cls_var_new.json')))
    cv = [list(a) + [v for v in b if v not in a] for a, b in zip(c0, c1)]
    t0 = time.time(); Xi = G.prep(d['X']); M = torch.tensor(np.load(os.path.join(ds_dir(), 'masks.npz'))['masks'], device=dev)
    co = G.Coarse(dev, half=dev != 'cpu'); rho, Sc = co(Xi, pairs, cv, M, R=R, per_var=P, bs=4096)
    del M; torch.cuda.empty_cache() if dev != 'cpu' else None
    def kf(i, S): return [(int(a),) + tuple(np.round(s.astype(np.float64), 3).tolist()) for a, s in zip(i, S)]
    ex = set(kf(ei, eS)); img, cls, S = [], [], []
    for q in range(len(pairs)):
        kept = 0; seen = set()
        for s in Sc[q]:
            k = kf([pairs[q, 0]], s[None])[0]
            if k in ex or k in seen: continue
            seen.add(k); img.append(pairs[q, 0]); cls.append(pairs[q, 1]); S.append(s); kept += 1
            if kept >= N: break
    nc = len(S); log(f'deep coarse {len(pairs)} pairs -> {nc} new starts (R{R} N{N}) + {len(jS)} jitter starts {time.time() - t0:.0f}s')
    img = np.concatenate([np.array(img, np.int64).reshape(-1), ji.astype(np.int64)]); cls = np.concatenate([np.array(cls, np.int64).reshape(-1), jc.astype(np.int64)])
    S = np.concatenate([np.array(S, np.float32).reshape(-1, 6), jS.astype(np.float32)])
    src = np.r_[np.full(nc, 3, np.int8), np.full(len(jS), 4, np.int8)]
    return img, cls, S, src, time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUTD, exist_ok=True); torch.set_num_threads(int(os.environ.get('NT', str(os.cpu_count()))))
    log('torch', torch.__version__, 'gpus', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())], 'ds', ds_dir(), 'jobs', JOBS)
    for job in JOBS.split(','):
        f = job.split(':'); kind, split, cfg = f[:3]; jid = job.replace(':', '_')
        if os.path.exists(os.path.join(OUTD, jid + '.npz')): log('skip', jid); continue
        d = load(split, 3 if SMOKE else None)
        if kind == 'refit':
            run_fit(jid, d['X'], d['img'], d['cls'], d['S'], d['src'], cfg)
        elif kind in ('deep', 'prec', 'dense', 'dense2', 'dense3', 'vlab'):
            o = {s[0]: int(s[1:]) for s in f[3:]}
            img, cls, S, src, tc = deep(d, split, o.get('R', 24), o.get('N', 12), o.get('P', 4), 'cuda:0' if torch.cuda.is_available() else 'cpu', 3 if SMOKE else None, kind)
            if SMOKE: keep = np.r_[np.where(src == 3)[0][:150], np.where(src == 4)[0][:150]]; img, cls, S, src = img[keep], cls[keep], S[keep], src[keep]
            run_fit(jid, d['X'], img, cls, S, src, cfg, extra=dict(coarse_sec=tc))
        elif kind == 'big':
            o = {s[0]: int(s[1:]) for s in f[3:]}
            if 'N' in o:   # image shard I of N (e.g. several CPU kernels)
                keep = np.arange(len(d['X'])) % o['N'] == o.get('I', 0); d['cand'] = np.where(keep[:, None], d['cand'], -1)
                m = keep[d['img']]; d.update(img=d['img'][m], cls=d['cls'][m], S=d['S'][m], src=d['src'][m])
            img, cls, S, src, tc = big(d, cfg, o.get('K', 32), o.get('R', 8), o.get('P', 6), 'cuda:0' if torch.cuda.is_available() else 'cpu', o.get('X', 0), o.get('O', 1) == 0, o.get('V', 0))
            if SMOKE: keep = np.r_[np.where(src < 2)[0], np.where(src == 2)[0][:300]]; img, cls, S, src = img[keep], cls[keep], S[keep], src[keep]
            run_fit(jid, d['X'], img, cls, S, src, cfg, extra=dict(coarse_sec=tc))
    log('ALL DONE')
