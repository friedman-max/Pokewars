import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(v,'1')
import sys; sys.path.insert(0,'.')
import numpy as np
from t13_erran import load
from t23_base import labeled
d=load(['tmpl12']); y=d['y']; pl=d['pl']; tl=d['tl']; tc=d['tc']
i1,i2=pl[:,0],pl[:,1]; a,b=tl[i1],tl[i2]; m=(tc[i1]>0.99)&(tc[i2]>0.99)
bins=[(0,0.001),(0.001,0.5),(0.5,2),(2,8),(8,9.5),(9.5,9.999),(9.999,11)]
def tab(nm,P,Y,mm):
    out=[]
    for lo,hi in bins:
        s=mm&(Y>=lo)&(Y<hi); out.append('%.4f(%d)'%(np.sqrt(np.mean((P[s]-Y[s])**2)),s.sum()))
    print(nm,' '.join(out))
for f in sys.argv[1:3]:
    M=np.load(f).astype(np.float64); tab('held '+os.path.basename(f),M[a,b],y,m&(np.abs(M[a,b]-y)<1.5))
la,lb,ly=labeled(); idx=np.random.RandomState(0).permutation(len(la)); Y=ly[idx[:15000]]*10
for f in sys.argv[3:]:
    tab('val '+os.path.basename(f),np.load(f),Y,np.ones(len(Y),bool))
