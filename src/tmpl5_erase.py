"""tmpl5 erasure model: generalized post-hoc random-erasing marginal + empirical-Bayes fit of its hyperparameters on
real truth fits (out/tmpl5/er_fitall_*.npz: held images with v3 truth conf > .99, truth fitted without erasure).
  erase_marginal5(x, mu, bg, sig, eps, valid, pe, pe2, hs, ws, pad)  - rect sizes hs x ws (integer px, uniform),
     rect top-left uniform over positions with the rect inside the 32-px frame padded by `pad` px (rect may extend
     beyond the frame by up to pad), fill = background, first erasure w.p. pe, second (independent) w.p. pe*pe2.
  python tmpl5_erase.py grid  -> prints total log-marginal over the grid (higher is better)."""
import os, sys, math, itertools, numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tmpl2_score import LOG2PI


def pll(x, m, sig, eps, valid):
    z = (x - m) / sig[:, None, None]
    lg = -0.5 * z ** 2 - torch.log(sig)[:, None, None] - 0.5 * LOG2PI
    hi = x >= 255; lo = x <= 0
    lhi = torch.special.log_ndtr((m - 254.5) / sig[:, None, None]); llo = torch.special.log_ndtr((0.5 - m) / sig[:, None, None])
    lin = torch.where(hi, lhi, torch.where(lo, llo, lg)); e = eps[:, None, None]
    return torch.logaddexp(torch.log1p(-e) + lin, torch.log(e / 256.0)) * valid


def rect_lme(g, hs, ws, pad):
    """log mean over (h, w, position) of exp(sum_{rect} g); g (b,32,32)."""
    if pad: g = F.pad(g, (pad,) * 4)
    I = F.pad(g.cumsum(1).cumsum(2), (1, 0, 1, 0)); lse = []
    for h in hs:
        for w in ws:
            s = I[:, h:, w:] - I[:, :-h, w:] - I[:, h:, :-w] + I[:, :-h, :-w]
            lse.append(torch.logsumexp(s.reshape(len(g), -1), 1) - math.log(s[0].numel()))
    return torch.logsumexp(torch.stack(lse, 1), 1) - math.log(len(lse))


def erase_marginal5(x, mu, bg, sig, eps, valid, pe=0.8, pe2=0.35, hs=(3, 4, 5, 6), ws=(3, 4, 5, 6), pad=0):
    g = pll(x, bg[:, None, None].expand_as(mu), sig, eps, valid) - pll(x, mu, sig, eps, valid)
    lm = rect_lme(g, hs, ws, pad)
    one = torch.log1p(-torch.tensor(pe2)) + lm; two = math.log(pe2) + 2 * lm if pe2 > 0 else torch.full_like(lm, -1e9)
    return torch.logaddexp(torch.tensor(math.log(1 - pe)) if pe < 1 else torch.tensor(-1e9), math.log(pe) + torch.logaddexp(one, two))


def load_fits(files):
    X, MU, BG, SG, EP, SIGN = [], [], [], [], [], []
    for f in files:
        z = np.load(f); X.append(z['X']); MU.append(z['mu']); BG.append(z['bg']); SG.append(z['sig']); EP.append(z['eps'])
    X = torch.tensor(np.concatenate(X).astype(np.float32)); valid = (~((X == 25) | (X == 245))).float()
    return X, torch.tensor(np.concatenate(MU)), torch.tensor(np.concatenate(BG)), torch.tensor(np.concatenate(SG)), torch.tensor(np.concatenate(EP)), valid


if __name__ == '__main__' and sys.argv[1] == 'grid':
    pre = sys.argv[2] if len(sys.argv) > 2 else 'er_fitall'
    fs = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out', 'tmpl5', f'{pre}_{s}.npz') for s in (1, 2)]
    x, mu, bg, sig, eps, valid = load_fits(fs); sg = sig.numpy()
    with torch.no_grad():
        base = None; res = []
        for (lo, hi), pad, pe, pe2 in itertools.product([(3, 6), (2, 7), (3, 8), (2, 9), (3, 10), (4, 12), (2, 12), (3, 14)], [0, 2, 4],
                                                        [0.8, 0.9, 1.0], [0.0, 0.1, 0.35]):
            r = range(lo, hi + 1)
            e = erase_marginal5(x, mu, bg, sig, eps, valid, pe, pe2, r, r, pad).numpy()
            res.append(((lo, hi), pad, pe, pe2, e.sum(), e[sg < 22].sum(), e[sg >= 27].sum()))
        res.sort(key=lambda t: -t[4]); ref = [t for t in res if t[0] == (3, 6) and t[1] == 0 and t[2] == 0.8 and t[3] == 0.35][0]
        print('reference (gen_model COMMON ~ (3..6, pad0, .8, .35)):', [round(v, 1) if isinstance(v, float) else v for v in ref])
        for t in res[:15]: print([round(float(v), 1) if isinstance(v, (float, np.floating)) else v for v in t])


def rect_lme_w(g, hw, logw, pad):
    """like rect_lme but over an explicit list of (h, w) with log weights (normalized inside)."""
    if pad: g = F.pad(g, (pad,) * 4)
    I = F.pad(g.cumsum(1).cumsum(2), (1, 0, 1, 0)); lse = []
    for h, w in hw:
        s = I[:, h:, w:] - I[:, :-h, w:] - I[:, h:, :-w] + I[:, :-h, :-w]
        lse.append(torch.logsumexp(s.reshape(len(g), -1), 1) - math.log(s[0].numel()))
    lw = torch.tensor(logw, dtype=torch.float32); lw = lw - torch.logsumexp(lw, 0)
    return torch.logsumexp(torch.stack(lse, 1) + lw[None], 1)


def tv_weights(a, b, r0=0.3, r1=3.3, N=32, ns=4000, seed=0):
    """torchvision-RandomErasing-like (h, w) distribution: area ~ U(a, b)*N^2, log aspect ~ U(log r0, log r1), rounded."""
    rng = np.random.default_rng(seed); ar = rng.uniform(a, b, ns) * N * N; r = np.exp(rng.uniform(np.log(r0), np.log(r1), ns))
    h = np.round(np.sqrt(ar * r)).astype(int); w = np.round(np.sqrt(ar / r)).astype(int); ok = (h >= 1) & (w >= 1) & (h < N) & (w < N)
    from collections import Counter
    c = Counter(zip(h[ok], w[ok])); hw = sorted(c); return hw, np.log([c[k] for k in hw])


def marg_w(x, mu, bg, sig, eps, valid, pe, pe2, hw, logw, pad):
    g = pll(x, bg[:, None, None].expand_as(mu), sig, eps, valid) - pll(x, mu, sig, eps, valid)
    lm = rect_lme_w(g, hw, logw, pad)
    one = torch.log1p(-torch.tensor(pe2)) + lm; two = math.log(pe2) + 2 * lm if pe2 > 0 else torch.full_like(lm, -1e9)
    return torch.logaddexp(torch.tensor(math.log(1 - pe)) if pe < 1 else torch.tensor(-1e9), math.log(pe) + torch.logaddexp(one, two))


def grid2(pre='er_fitall'):
    fs = [os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'out', 'tmpl5', f'{pre}_{s}.npz') for s in (1, 2)]
    x, mu, bg, sig, eps, valid = load_fits(fs); sg = sig.numpy(); res = []
    cands = {}
    for lo, hi in [(2, 8), (2, 9), (2, 10), (1, 9), (2, 11)]:
        cands[f'U{lo}-{hi}'] = ([(h, w) for h in range(lo, hi + 1) for w in range(lo, hi + 1)], None)
    for a, b in [(0.01, 0.05), (0.01, 0.08), (0.02, 0.08), (0.02, 0.1), (0.02, 0.12), (0.01, 0.1), (0.02, 0.15)]:
        for r1 in (2.0, 3.3):
            hw, lw = tv_weights(a, b, 1 / r1, r1); cands[f'TV{a}-{b}r{r1}'] = (hw, lw)
    with torch.no_grad():
        for nm, (hw, lw) in cands.items():
            lw = np.zeros(len(hw)) if lw is None else lw
            for pad, pe, pe2 in itertools.product([0, 1], [0.9, 1.0], [0.2, 0.35, 0.5]):
                e = marg_w(x, mu, bg, sig, eps, valid, pe, pe2, hw, lw, pad).numpy()
                res.append((nm, pad, pe, pe2, float(e.sum()), float(e[sg < 22].sum()), float(e[sg >= 27].sum())))
    res.sort(key=lambda t: -t[4])
    for t in res[:20]: print(t[:4], [round(v, 1) for v in t[4:]])
    return res


if __name__ == '__main__' and sys.argv[1] == 'grid2': grid2(*(sys.argv[2:3]))
