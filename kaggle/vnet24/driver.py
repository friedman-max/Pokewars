"""t24 verification-net kernel driver (kaggle/vnet24/build.sh inlines src/t24_lib.py). Trains the listwise verification CNN on the
labeled template fits (labrows.npz + lab.npz from pokewars-tgpu-inputs), reports lab-val metrics, scores held / test candidate rows.
CFGS (json list): tag, w, epochs, lr, seed, val (fraction of labeled images held out; the val model is also the scoring model)."""
import os, sys, json, time, glob, types
import numpy as np, pandas as pd, torch
CFGS = json.loads(os.environ.get('CFGS', '__CFGS__'))
OUTD = '/kaggle/working' if os.path.exists('/kaggle/working') else os.environ.get('OUTD', 'vnet_out')
L = types.ModuleType('t24_lib'); exec(LIB_SRC, L.__dict__)  # noqa: F821
POSE = ['ang', 'scale', 'tx', 'ty', 'shear', 'aniso', 'blur', 'sig']


def find(name):
    f = glob.glob(f'/kaggle/input/**/{name}', recursive=True) or glob.glob(os.path.join(os.environ.get('DS', '.'), '**', name), recursive=True)
    return f[0]


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


if __name__ == '__main__':
    os.makedirs(OUTD, exist_ok=True); log('torch', torch.__version__, 'dev', L.DEV, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')
    L.set_masks(np.load(find('masks.npz'))['masks'])
    z = np.load(find('labrows.npz')); R = pd.DataFrame({k: z[k] for k in z.files}); X = np.load(find('lab.npz'))['X']
    if os.environ.get('SMOKE') == '1': R = R[R.li < 300].reset_index(drop=True)
    t0 = time.time(); Xin = L.build_inputs(X, R); log('lab inputs', tuple(Xin.shape), f'{time.time() - t0:.0f}s')
    splits = {s: np.load(find(f'{s}_rows.npz')) for s in ('held', 'test')}
    for c in CFGS:
        tag = c['tag']; nimg = int(R.li.max()) + 1; va = np.random.default_rng(1).random(nimg) < c.get('val', 0.1); imgs = np.arange(nimg)
        net = L.train_net(Xin, R.li.values, R.y.values, imgs[~va], imgs[va], c.get('epochs', 12), seed=c.get('seed', 0), w=c.get('w', 32),
                          lr=c.get('lr', 2e-3), log=lambda m: log(tag, m))
        torch.save(net.state_dict(), os.path.join(OUTD, f'vnet_{tag}.pt'))
        vm = np.where(va[R.li.values])[0]; vl = L.predict(net, Xin[torch.tensor(vm, device=Xin.device)])
        np.savez(os.path.join(OUTD, f'val_{tag}.npz'), vl=vl, **{k: R[k].values[vm] for k in ('li', 'cls', 'y', 's', 'low')})
        for s, d in splits.items():
            ui = d['ui']; img = d['img']; out = np.zeros(len(img), np.float32); t0 = time.time()
            nimg_chunk = 2000 if os.environ.get('SMOKE') != '1' else 50; last = len(ui) if os.environ.get('SMOKE') != '1' else 100
            for a in range(0, last, nimg_chunk):
                u = ui[a:a + nimg_chunk]; m = np.where((img >= u[0]) & (img <= u[-1]))[0]
                df = pd.DataFrame({k: d[k][m] for k in ['img', 'cls', 'v', 'flip'] + POSE}); df['li'] = np.searchsorted(u, df.img.values)
                out[m] = L.predict(net, L.build_inputs(d['X'][a:a + nimg_chunk], df))
            np.savez(os.path.join(OUTD, f'vnet_{tag}_{s}.npz'), img=img, cls=d['cls'], vl=out); log(tag, s, len(img), 'rows scored', f'{time.time() - t0:.0f}s')
    log('ALL DONE')
