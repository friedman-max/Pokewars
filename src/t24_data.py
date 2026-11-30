"""t24: labeled-image template fits for the candidate-verification net.
Selection: non-held labeled train images (t18_labfit.lab_table), per class --nr random + --nl lowest-SNR (proxy: smoothed p90-p10
contrast / robust neighbour-difference noise sd). Candidates: truth + --neg negatives sampled from the truth class's top-20
confusers (co-occurrence of classes in the tmpl20 top-8 of test + held images, symmetric). Kernel job vlab:lab:a2:R16:N6:P4
(deep() search: coarse top-R over all variants, best N kept, refined with cfg a2).
  python -I t24_data.py  -> out/t24/lab_sel.npz, kaggle/tgpu/ds/lab.npz, kaggle/tgpu/ds/vlab_lab.npz"""
import os, sys, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pipeline import P
from t18_labfit import lab_table


def snr_proxy(X):
    x = X.astype(np.float32); out = np.zeros(len(x), np.float32)
    for a in range(0, len(x), 8192):
        b = x[a:a + 8192]; valid = (b != 25) & (b != 245)
        d = np.abs(np.diff(b, axis=2)); vd = valid[:, :, 1:] & valid[:, :, :-1]
        sd = np.array([np.median(di[v]) if v.sum() > 20 else 99 for di, v in zip(d, vd)]) * 1.4826 / np.sqrt(2)
        p = np.pad(b, ((0, 0), (1, 1), (1, 1)), mode='edge'); sm = sum(p[:, i:i + 32, j:j + 32] for i in range(3) for j in range(3)) / 9
        c = np.percentile(sm.reshape(len(b), -1), 90, 1) - np.percentile(sm.reshape(len(b), -1), 10, 1)
        out[a:a + 8192] = c / np.maximum(sd, 1)
    return out


def confusers(top=8, keep=20):
    C = np.zeros((1025, 1025), np.float32)
    for s in ('test', 'unl'):
        I = np.load(P('probs', f'tmpl20_{s}_top32.npz'))['idx'].astype(np.int64)
        a = np.repeat(I[:, 0], top - 1); b = I[:, 1:top].reshape(-1); np.add.at(C, (a, b), 1); np.add.at(C, (b, a), 1)
    np.fill_diagonal(C, -1); return np.argsort(-C, 1)[:, :keep], C


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nr', type=int, default=12); ap.add_argument('--nl', type=int, default=8)
    ap.add_argument('--neg', type=int, default=11); g = ap.parse_args(); rng = np.random.default_rng(24)
    L = lab_table(); Xa = np.load(P('data', 'images', 'train_u8.npy'), mmap_mode='r')
    X = np.asarray(Xa[np.sort(L.i.values)]); order = np.argsort(L.i.values); snr = np.zeros(len(L), np.float32)
    snr[order] = snr_proxy(X); L['snr'] = snr; del X
    print('labeled non-held', len(L), 'snr pct 5/25/50/75', np.percentile(snr, [5, 25, 50, 75]).round(2), flush=True)
    sel = []
    for c, d in L.groupby('c'):
        lo = d.nsmallest(g.nl, 'snr'); rest = d.drop(lo.index).sample(g.nr, random_state=int(c)); sel.append(lo.assign(low=1)); sel.append(rest.assign(low=0))
    import pandas as pd
    S = pd.concat(sel).sort_values(['c', 'i']).reset_index(drop=True); CF, C = confusers()
    cand = np.full((len(S), 1 + g.neg), -1, np.int64); cand[:, 0] = S.c.values
    for k, c in enumerate(S.c.values): cand[k, 1:] = rng.choice(CF[c], g.neg, replace=False)
    X = np.stack([np.asarray(Xa[i]) for i in S.i.values])
    pairs = np.stack([np.repeat(np.arange(len(S)), cand.shape[1]), cand.reshape(-1)], 1).astype(np.int32)
    np.savez(P('out', 't24', 'lab_sel.npz'), i=S.i.values, c=S.c.values, snr=S.snr.values, low=S.low.values, cand=cand, CF=CF)
    ds = P('kaggle', 'tgpu', 'ds')
    np.savez_compressed(os.path.join(ds, 'lab.npz'), X=X, ix=S.i.values, cand=cand.astype(np.int16), img=np.zeros(0, np.int32),
                        cls=np.zeros(0, np.int16), S=np.zeros((0, 6), np.float32), src=np.zeros(0, np.int8))
    np.savez_compressed(os.path.join(ds, 'vlab_lab.npz'), pairs=pairs, js_img=np.zeros(0, np.int32), js_cls=np.zeros(0, np.int16),
                        js_S=np.zeros((0, 6), np.float32), ex_img=np.zeros(0, np.int32), ex_S=np.zeros((0, 6), np.float32))
    print('images', len(S), 'pairs', len(pairs), 'low-snr images', int(S.low.sum()), 'snr sel mean', S.snr.mean().round(2), flush=True)
    print('example confusers', {c: CF[c, :6].tolist() for c in (0, 24, 100)})
