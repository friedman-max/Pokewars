"""t28: look-alike specialist = one CNN over the class subset C (union of the top look-alike pairs, finizen/palafin
excluded), trained on synthetic images from the calibrated t20 generator (joint style rows of the t18 labeled truth fits,
per-class variant weights; classes uniform), optionally mixed with half of the real labeled images of C (other half = val).
Pair log-likelihood ratio of a,b in C = logit_a - logit_b. Training/scoring runs on Kaggle (kaggle/spec28, src/t28_lib.py).
  python -I t28_spec.py pairs   -> out/t28/spec_pairs.json (pairs + class subset)
  python -I t28_spec.py real    synthetic-vs-real image statistics for the subset classes (out/t28/real.log)
  python -I t28_spec.py pack    -> kaggle/spec28_ds/{spec.npz, masks_sub.npz, gen.npz}
  python -I t28_spec.py eval --kd DIR --tag T   real labeled images (val half / all): per-pair acc / log loss"""
import os, sys, json, math, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import torch, torch.nn as nn, torch.nn.functional as F
from pipeline import P
from t28_lib import Gen, Net, norm, tta

OUT = P('out', 't28'); os.makedirs(OUT, exist_ok=True)


# ---------------- pairs / subset ----------------
def make_pairs(npair=30):
    c = json.load(open(P('out', 't28', 'cand.json')))
    pr = [(r['a'], r['b']) for r in c if {r['a'], r['b']} != {236, 523}][:npair]
    cls = sorted({x for p in pr for x in p})
    json.dump(dict(pairs=pr, cls=cls), open(os.path.join(OUT, 'spec_pairs.json'), 'w'))
    print(len(pr), 'pairs', len(cls), 'classes', cls)


def load_pairs():
    z = json.load(open(os.path.join(OUT, 'spec_pairs.json'))); return [tuple(p) for p in z['pairs']], z['cls']


def make_gen(cls, dev='cpu'):
    return Gen(np.load(P('kaggle', 'tgpu', 'ds', 'masks.npz'))['masks'], P('kaggle', 'synth_ds', 'gen.npz'), cls, dev)


# ---------------- real images ----------------
def labeled(cls):
    """unique labeled train images of the subset classes -> (train_u8 index, subset label)."""
    tr = pd.read_csv(P('data', 'train.csv')).dropna(subset=['pokemon_id1'])
    nm = open(P('data', 'images', 'train_names.txt')).read().split(); pos = {n: i for i, n in enumerate(nm)}
    im = np.r_[tr.noisy_image1.values, tr.noisy_image2.values]; c = np.r_[tr.pokemon_id1.values, tr.pokemon_id2.values].astype(int) - 1
    df = pd.DataFrame(dict(i=[pos[os.path.basename(x)] for x in im], c=c)).drop_duplicates('i')
    cp = {c: k for k, c in enumerate(cls)}; df = df[df.c.isin(cls)]
    return df.i.values, np.array([cp[c] for c in df.c.values])


def held_test_index():
    from t13_erran import load
    from pipeline import test_pairs
    nm = open(P('data', 'images', 'train_names.txt')).read().split(); pos = {n: i for i, n in enumerate(nm)}
    hn = np.load(os.path.join(P('out', 't13'), 'cache_tmpl12.npz'), allow_pickle=True)['hn']
    ih = np.array([pos[os.path.basename(x)] for x in hn])
    tn = open(P('data', 'images', 'test_names.txt')).read().split(); tpos = {n: i for i, n in enumerate(tn)}
    _, names = test_pairs(); it = np.array([tpos[os.path.basename(x)] for x in names])
    return ih, it


def img_stats(x):
    """x (n,32,32) float -> per-image [bg median, fg (10th pct), noise sd (MAD of horiz diff), S&P rate, dark fraction]."""
    x = np.asarray(x, np.float64); f = x.reshape(len(x), -1)
    bg = np.median(f, 1); fg = np.percentile(f, 10, 1)
    dd = np.diff(x, axis=2).reshape(len(x), -1); sd = np.median(np.abs(dd - np.median(dd, 1, keepdims=True)), 1) * 1.4826 / math.sqrt(2)
    sp = ((f == 25) | (f == 245)).mean(1); dark = (f < (bg + fg)[:, None] / 2).mean(1)
    return np.c_[bg, fg, sd, sp, dark]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--npair', type=int, default=30)
    ap.add_argument('--kd', default=P('out', 't28', 'k')); ap.add_argument('--tag', default='A')
    g = ap.parse_args(); torch.set_num_threads(4)
    if g.mode == 'pairs': return make_pairs(g.npair)
    pairs, cls = load_pairs(); K = len(cls)
    X = np.load(P('data', 'images', 'train_u8.npy'), mmap_mode='r')
    if g.mode == 'real':
        gen = make_gen(cls); torch.manual_seed(0); xs, ys = gen(20000); S = img_stats(xs.numpy()); ys = ys.numpy()
        li, ly = labeled(cls); R_ = img_stats(np.stack([X[i] for i in li]))
        names = ['bg', 'fg', 'noise_sd', 'sp_rate', 'dark_frac']
        print(f'synthetic n={len(S)}  real labeled n={len(R_)} (classes {K})')
        for j, n in enumerate(names):
            print(f'  {n:10s} syn pct5/50/95 {np.percentile(S[:, j], [5, 50, 95]).round(3)}  real {np.percentile(R_[:, j], [5, 50, 95]).round(3)}')
        print('  per-class median dark_frac syn vs real:')
        for k, c in enumerate(cls): print(f'    {c:4d} {np.median(S[ys == k, 4]):.3f} {np.median(R_[ly == k, 4]):.3f}')
        return
    if g.mode == 'pack':
        od = P('kaggle', 'spec28_ds'); os.makedirs(od, exist_ok=True)
        z = np.load(P('kaggle', 'synth_ds', 'gen.npz')); m = np.isin(z['vc'], cls); uv = np.unique(z['vv'][m])
        Mk = np.load(P('kaggle', 'tgpu', 'ds', 'masks.npz'))['masks']
        # remap variant ids to the subset mask table
        vv = np.searchsorted(uv, z['vv'][m]).astype(np.int32)
        np.savez_compressed(os.path.join(od, 'gen_sub.npz'), style=z['style'], cols=z['cols'], vc=z['vc'][m], vv=vv, vw=z['vw'][m], masks=Mk[uv])
        li, ly = labeled(cls); rng = np.random.default_rng(28); fold = np.zeros(len(li), np.int8)
        for k in range(K):
            j = np.where(ly == k)[0]; rng.shuffle(j); fold[j[: len(j) // 2]] = 1
        ih, it = held_test_index()
        Ih = np.load(P('probs', 'tmpl20_unl_top32.npz'))['idx']; It = np.load(P('probs', 'tmpl20_test_top32.npz'))['idx']
        sh = np.where(np.isin(Ih[:, :2], cls).any(1))[0]; st = np.where(np.isin(It[:, :2], cls).any(1))[0]
        T = np.load(P('data', 'images', 'test_u8.npy'), mmap_mode='r')
        np.savez_compressed(os.path.join(od, 'spec.npz'), cls=np.array(cls), pairs=np.array(pairs),
                            Xl=np.stack([X[i] for i in li]), yl=ly, fold=fold, il=li,
                            Xh=np.stack([X[i] for i in ih[sh]]), sh=sh, Xt=np.stack([T[i] for i in it[st]]), st=st)
        json.dump({'title': 'pokewars-t28-spec', 'id': 'friedmanmaxcornell/pokewars-t28-spec', 'licenses': [{'name': 'CC0-1.0'}]},
                  open(os.path.join(od, 'dataset-metadata.json'), 'w'))
        print('packed: classes', K, 'masks', len(uv), 'lab', len(li), 'held sel', len(sh), 'test sel', len(st))
        return
    if g.mode == 'eval':
        z = np.load(P('kaggle', 'spec28_ds', 'spec.npz')); r = np.load(os.path.join(g.kd, f'{g.tag}_scores.npz'))
        lp, ly, fold = r['lab'].astype(np.float64), z['yl'], z['fold']; trf = int(r['trainfold']) if 'trainfold' in r.files else -1
        val = fold != trf
        print(f'[{g.tag}] subset top-1 real labeled (val n {val.sum()}): {np.mean(lp[val].argmax(1) == ly[val]):.4f}; '
              f'synthetic val {float(r["synacc"]):.4f}')
        cp = {c: k for k, c in enumerate(cls)}; tot = []
        for a, b in pairs:
            ka, kb = cp[a], cp[b]; m = val & ((ly == ka) | (ly == kb)); zz = lp[m, ka] - lp[m, kb]; ya = ly[m] == ka
            ll = np.logaddexp(0, -np.where(ya, zz, -zz)); tot.append((m.sum(), ll.sum(), ((zz > 0) == ya).sum()))
            # calibration: best temperature on these images
            ts = [np.mean(np.logaddexp(0, -np.where(ya, zz * t, -zz * t))) for t in (0.5, 1, 2)]
            print(f'  {a:4d}/{b:4d} n {m.sum():4d} acc {np.mean((zz > 0) == ya):.3f} logloss {ll.mean():.3f} (T .5/1/2 {ts[0]:.3f}/{ts[1]:.3f}/{ts[2]:.3f}) |z| med {np.median(np.abs(zz)):.2f}')
        t = np.array(tot); print(f'  all pairs: n {t[:, 0].sum():.0f} acc {t[:, 2].sum() / t[:, 0].sum():.3f} logloss {t[:, 1].sum() / t[:, 0].sum():.3f}')
        return


if __name__ == '__main__':
    main()
