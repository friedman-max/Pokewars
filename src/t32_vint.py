import sys; sys.path.insert(0,'.')
from t23_base import *
a,b,y=labeled()
idx=np.random.RandomState(0).permutation(len(a)); va=idx[:15000]; A,B,Y=a[va],b[va],y[va]*10
p=np.mean([np.load(f) for f in sys.argv[1:]],0)
lg=lambda v: np.log(np.clip(v/10,1e-3,1-1e-3)/(1-np.clip(v/10,1e-3,1-1e-3)))
m=(p>0.3)&(p<9.7); r=(Y-p)
print('rmse', np.sqrt(np.mean(r**2)), 'mid n', m.sum(), 'mean r mid', r[m].mean())
# type pair table: attacker has type i, defender has type j -> mean r (z-score)
Z=np.zeros((19,19)); C=np.zeros((19,19))
for ti in range(1,19):
    hi=(t1[A]==ti)|(t2[A]==ti)
    for tj in range(1,19):
        s=m&hi&((t1[B]==tj)|(t2[B]==tj)); C[ti,tj]=s.sum()
        if s.sum()>30: Z[ti,tj]=r[s].mean()/(r[m].std()/np.sqrt(s.sum()))
print('max |z| type-pair', np.abs(Z).max().round(2), 'n |z|>3:', (np.abs(Z)>3).sum(), 'of', (C>30).sum())
o=np.dstack(np.unravel_index(np.argsort(-np.abs(Z).ravel())[:8],Z.shape))[0]
for i,j in o: print(i,j,Z[i,j].round(2),C[i,j])
