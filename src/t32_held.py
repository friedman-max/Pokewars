import os
for v in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ.setdefault(v,'1')
import sys; sys.path.insert(0,'.')
import numpy as np
from pipeline import P
from t13_erran import load, run
d=load(['tmpl12']); zh=np.load(P('probs','tmpl20_unl_top32.npz')); zt=np.load(P('probs','tmpl20_test_top32.npz'))
Ih,Lh=zh['idx'].astype(np.int64),zh['logp']; dd=dict(d,It=zt['idx'].astype(np.int64),Lt=zt['logp'])
y=d['y']; pl=d['pl']; tl=d['tl']; tc=d['tc']
print('pl shape',pl.shape)
i1,i2=pl[:,0],pl[:,1]
top1=Ih[:,0]; ok1=top1[i1]==tl[i1]; ok2=top1[i2]==tl[i2]; conf=(tc[i1]>0.99)&(tc[i2]>0.99)
cat=np.where(ok1&ok2,0,np.where(ok1^ok2,1,2))
E={}
for f in sys.argv[1:]:
    M=np.load(f).astype(np.float64); p=run(dd,Ih,Lh,M=M); e=(p-y)**2; E[f]=e
    a,b=tl[i1],tl[i2]; mt=M[a,b]; m=conf
    print(os.path.basename(f),'held %.4f'%np.sqrt(e.mean()),'trueM rmse(conf) %.4f'%np.sqrt(np.mean((mt[m]-y[m])**2)), 'SSE by cat', [round(e[cat==k].sum(),1) for k in range(3)])
fs=list(E)
for f in fs[1:]:
    de=E[f]-E[fs[0]]; print(os.path.basename(f),'- first: dSSE by cat',[round(de[cat==k].sum(),1) for k in range(3)],'both-right conf rows', round(de[(cat==0)&conf].sum(),1))
