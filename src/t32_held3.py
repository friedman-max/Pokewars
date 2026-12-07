import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(v,'1')
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from t13_erran import load
d=load(['tmpl12']); y=d['y']; pl=d['pl']; tl=d['tl']; tc=d['tc']
i1,i2=pl[:,0],pl[:,1]; a,b=tl[i1],tl[i2]; m=(tc[i1]>0.99)&(tc[i2]>0.99)
A=np.load(sys.argv[1]).astype(np.float64)[a,b]; B=np.load(sys.argv[2]).astype(np.float64)[a,b]
h3=np.load('../out/t32/h3_init.npy')
ea,eb=A-y,B-y; r=m&(np.abs(ea)<1.5)&(np.abs(eb)<1.5)
de=ea**2-eb**2
print('total dSSE robust', de[r].sum().round(2))
df=pd.DataFrame(dict(ca=h3[a],cb=h3[b],de=de,r=r))
print(df[df.r].groupby(['ca','cb']).de.agg(['sum','count']).round(2))
# bias
for k,(nm,e) in enumerate([('A',ea),('B',eb)]):
    print(nm,'mean err by class diff', [round(e[r&(h3[a]-h3[b]==q)].mean(),4) for q in (-2,-1,0,1,2)])
# labeled train analog using lab rows? compare to sim
