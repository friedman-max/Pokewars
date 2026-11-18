"""Write a submission CSV. Usage: python make_submission.py OUT.csv [--T 0.7] [--cnn TAG --wc 0.7] [--pseudo pseudo_cc.npz --pconf 0.99]"""
import argparse, numpy as np, pandas as pd
from pipeline import *
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--T', type=float, default=0.7)
ap.add_argument('--cnn', default=''); ap.add_argument('--wc', type=float, default=1.0)
ap.add_argument('--excl', type=float, default=0); ap.add_argument('--matrix', default='matrix_ens_abd.npy'); ap.add_argument('--pseudo', default=''); ap.add_argument('--pconf', type=float, default=0.99)
g = ap.parse_args()
M = np.load(P('models', g.matrix)); mask = known_mask(P('out', g.pseudo), g.pconf) if g.pseudo else known_mask()
pairs, _ = test_pairs()
I, L = load_topk(P('probs', 'committee_test_top32.npz'))
if g.cnn:
    CI, CL = load_topk(P('probs', f'{g.cnn}_test_top32.npz')); I, L = pool([(I, L), (CI, CL)], [g.wc, 1 - g.wc])
p = predict_excl(M, mask, I, L, pairs, g.T, g.excl)[0] if g.excl else predict(M, mask, I, L, pairs, g.T)
ss = pd.read_csv(P('data', 'sample_submission.csv')); ss['result'] = p; ss.to_csv(g.out, index=False)
print(g.out, p.mean(), p.std())
