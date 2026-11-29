import sys,os; sys.path.insert(0,'/home/user/Pokewars/src')
import numpy as np
from pipeline import P
from t13_erran import load, run
d=load(['tmpl12']); zh=np.load(P('probs','tmpl20_unl_top32.npz')); zt=np.load(P('probs','tmpl20_test_top32.npz'))
d.update(Ih=zh['idx'].astype(np.int64),Lh=zh['logp'].astype(np.float64),It=zt['idx'].astype(np.int64),Lt=zt['logp'].astype(np.float64))
y=d['y']; L=lambda f: np.load(f).astype(np.float64)
old6=np.mean([L(f) for f in [P('out','mat2',f'fin_nh{s}_M.npy') for s in (1,2,3)]+[P('out','t13',f'm_nh{s}_M.npy') for s in (4,5,6)]],0)
w6=L(P('out','t21','cpu','nh_w1_6_M.npy')); t19=L(P('out','t19','nh_ens_M.npy'))
ref=(run(d,M=old6)-y)**2
def ev(n,M):
    e=(run(d,M=M)-y)**2; de=e-ref; print(f'{n:28s} held {np.sqrt(e.mean()):.4f} ({np.sqrt(e[0::2].mean()):.4f}/{np.sqrt(e[1::2].mean()):.4f}) dSSE vs old6 {de.sum():+.1f} ({de[0::2].sum():+.1f}/{de[1::2].sum():+.1f})',flush=True)
for w in (0.3,0.5,0.7,1.0): ev(f'old6*{1-w:.1f}+wide6*{w}',(1-w)*old6+w*w6)
ev('(old6+wide6+t19)/3',(old6+w6+t19)/3)
w10=np.mean([L(P('out','t21','cpu',f'nh_w1_s{s}_M.npy')) for s in range(1,11)],0); np.save(P('out','t21','cpu','nh_w1_10_M.npy'),w10)
ev('wide10',w10)
for w in (0.5,0.7): ev(f'old6*{1-w:.1f}+wide10*{w}',(1-w)*old6+w*w10)
