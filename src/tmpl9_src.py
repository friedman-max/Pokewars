"""tmpl9 sprite-source screen on labeled NON-held train images of Gen I/II classes (species <= 251; truth labels from
out/provenance/labeled_idx.npz): fit the TRUE class with
  base : all tmpl8 variants of the class (tmpl5 + game-version sprites), coarse4 R=8 + refine8 cfg a1
  <set>: only the new variants of one tmpl9 source set (tmpl9_masks kinds '<set>f/b'), coarse4 R=4 + refine8 cfg a1
score = ll + 1.2 * erase (per image best start); gain = set - base. Resumable: out/tmpl9/src/<name>.npz
  NT=2 python tmpl9_src.py --sets base,sg_rg,sg_rb,sg_gs [--assets out/tmpl9/assets] [--n1 800 --n2 400]
  python tmpl9_src.py --report"""
import os, sys, json, argparse, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl4_lib import *
import tmpl4_score as t4
from tmpl8_lib import refine8
from tmpl8_run import CFG

O = P('out', 'tmpl9', 'src'); os.makedirs(O, exist_ok=True)


def sample(n1, n2, seed=0):
    z = np.load(P('out', 'provenance', 'labeled_idx.npz')); idx, lab = z['idx'], z['lab'] - 1
    c2d = np.load(P('out', 'provenance', 'assets', 'class_to_dex_checked.npy'))
    nm = [l.strip() for l in open(P('data', 'images', 'train_names.txt'))]
    hs = set(os.path.basename(n) for n in pooled()['hn'])
    ok = np.array([nm[i] not in hs for i in idx]); dex = c2d[lab]
    rng = np.random.default_rng(seed)
    a = rng.choice(np.where(ok & (dex <= 151))[0], n1, replace=False); b = rng.choice(np.where(ok & (dex > 151) & (dex <= 251))[0], n2, replace=False)
    s = np.r_[a, b]; return idx[s], lab[s]


def load_assets(root):
    meta = json.load(open(os.path.join(root, 'variants_meta.json')))['meta']
    spv = {int(k): v for k, v in json.load(open(os.path.join(root, 'species_variants.json'))).items()}
    return meta, spv, np.load(os.path.join(root, 'masks.npz'))['masks']


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--sets', default='base'); ap.add_argument('--assets', default=P('out', 'tmpl9', 'assets'))
    ap.add_argument('--n1', type=int, default=800); ap.add_argument('--n2', type=int, default=400); ap.add_argument('--report', action='store_true')
    ap.add_argument('--cfg', default='a1'); ap.add_argument('--R', type=int, default=4)
    g = ap.parse_args()
    c2d = np.load(P('out', 'provenance', 'assets', 'class_to_dex_checked.npy'))
    if g.report:
        b = np.load(os.path.join(O, 'base.npz')); y = b['y']; g1 = c2d[y] <= 151; sb = b['s']
        print(f'base n {len(sb)}  sig med {np.median(b["sig"]):.1f}')
        sb = sb.copy()
        for f in ['sg_rg', 'sg_rb', 'sg_gs']:   # second baseline: tmpl8 + Sugimori artwork (gain2 columns)
            if os.path.exists(os.path.join(O, f + '.npz')): z = np.load(os.path.join(O, f + '.npz')); sb = np.where(z['has'], np.maximum(sb, z['s']), sb)
        for f in sorted(os.listdir(O)):
            if f == 'base.npz' or not f.endswith('.npz'): continue
            z = np.load(os.path.join(O, f)); has = z['has'].astype(bool); gn = np.where(has, z['s'] - sb, 0)
            print(f'{f[:-4]:10s} cover {has.mean():.2f}  gain>5 g1 {np.mean(gn[g1] > 5):.3f} g2 {np.mean(gn[~g1] > 5):.3f}  gain>20 g1 {np.mean(gn[g1] > 20):.3f} g2 {np.mean(gn[~g1] > 20):.3f}  '
                  f'mean relu gain g1 {np.maximum(gn[g1], 0).mean():6.2f} g2 {np.maximum(gn[~g1], 0).mean():6.2f}')
        raise SystemExit
    idx, y = sample(g.n1, g.n2)
    Xall = np.load(P('data', 'images', 'train_u8.npy'), mmap_mode='r'); X = np.asarray(Xall[np.sort(idx)])[np.argsort(np.argsort(idx))]
    meta, spv, M = load_assets(g.assets); kind = {x['vid']: x['kind'] for x in meta}
    sp8 = {int(k): v for k, v in json.load(open(P('out', 'tmpl8', 'assets', 'species_variants.json'))).items()}
    Xi, _ = t4.prep(X); pairs = np.c_[np.arange(len(X)), y].astype(np.int64)
    for s in g.sets.split(','):
        out = os.path.join(O, f'{s}.npz')
        if os.path.exists(out): continue
        t0 = time.time()
        if s == 'base': cv = [sp8.get(int(c2d[c]), []) for c in range(1025)]; R = 8
        else:
            ks = set(s.split('+')); R = g.R
            cv = [[v for v in spv.get(int(c2d[c]), []) if kind.get(v, '')[:-1] in ks] for c in range(1025)]
        has = np.array([len(cv[c]) > 0 for c in y]); pr = pairs[has]
        sc = np.full(len(X), -1e9, np.float32); bv = np.full(len(X), -1); sig = np.zeros(len(X), np.float32); fl = np.zeros(len(X), np.float32)
        if len(pr):
            _, Sn = t4.coarse4(Xi, pr, cv, M, R=R); img = np.repeat(pr[:, 0], R); S = Sn.reshape(-1, 6).astype(np.float32)
            ll, par = refine8(X, img, S, M, **CFG[g.cfg]); v = ll + 1.2 * par['erase']
            for i in np.argsort(v):
                sc[img[i]] = v[i]; bv[img[i]] = int(S[i, 0]); sig[img[i]] = par['sig'][i]; fl[img[i]] = S[i, 1]
        np.savez(out, idx=idx, y=y, has=has, s=sc, vid=bv, sig=sig, flip=fl)
        print(s, 'pairs', len(pr), f'{time.time() - t0:.0f}s', flush=True)
