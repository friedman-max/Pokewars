"""Score candidates on 12,000 held battles (unlabeled-ID train rows; tracks the public LB closely)."""
import sys, numpy as np, pandas as pd
from pipeline import *
M = np.load(P('models', 'matrix_ens_abd.npy')); mask = known_mask()
pl, y, _ = held()
CI, CL = load_topk(P('probs', 'committee_held_top32.npz'))
for T in [0.5, 0.7, 1.0]:
    print('committee T', T, rmse(predict(M, mask, CI, CL, pl, T), y), flush=True)
for tag in sys.argv[1:]:   # e.g. cnn1 -> probs/cnn1_unl_top32.npz + probs/cnn1_unl_names.csv
    UI, UL = load_topk(P('probs', f'{tag}_unl_top32.npz'))
    un = pd.read_csv(P('probs', f'{tag}_unl_names.csv')).iloc[:, 0].values
    pos = {n: i for i, n in enumerate(un)}; sel = np.array([pos[n] for n in held_names()])
    HI, HL = UI[sel], UL[sel]
    print(tag, 'argmax agreement with committee', float((HI[:, 0] == CI[:, 0]).mean()))
    for T in [0.7, 1.0]: print(tag, 'alone T', T, rmse(predict(M, mask, HI, HL, pl, T), y), flush=True)
    for wc in [0.5, 0.7, 0.85]:
        I, L = pool([(CI, CL), (HI, HL)], [wc, 1 - wc])
        for T in [0.5, 0.7]: print(tag, 'pool wc', wc, 'T', T, rmse(predict(M, mask, I, L, pl, T), y), flush=True)
