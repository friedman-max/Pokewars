import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(v,'1')
import sys; sys.path.insert(0,'.')
import numpy as np
from t13_erran import load
d=load(['tmpl12']); y=d['y']; pl=d['pl']; tl=d['tl']; tc=d['tc']
i1,i2=pl[:,0],pl[:,1]; a,b=tl[i1],tl[i2]; m=(tc[i1]>0.99)&(tc[i2]>0.99)
print('held conf rows', m.sum(), 'a<b frac', np.mean(a[m]<b[m]))
for f in sys.argv[1:]:
    M=np.load(f).astype(np.float64); mt=M[a,b]
    mid=m&(mt>0.2)&(mt<9.8)
    print(os.path.basename(f), 'rmse %.4f'%np.sqrt(np.mean((mt[m]-y[m])**2)), 'acc %.4f'%np.mean((mt[m]>5)==(y[m]>5)), 'mid n %d rmse %.4f'%(mid.sum(), np.sqrt(np.mean((mt[mid]-y[mid])**2))))
print('--- robust (|err|<1.5) ---')
for f in sys.argv[1:]:
    M=np.load(f).astype(np.float64); mt=M[a,b]; e=mt-y
    r=m&(np.abs(e)<1.5); print(os.path.basename(f),'n %d rmse %.4f big %d'%(r.sum(),np.sqrt(np.mean(e[r]**2)),(m&(np.abs(e)>=1.5)).sum()))
