import sys; sys.path.insert(0,'.')
from t23_base import *
M=np.load('../out/t25/all_h10_M.npy').astype(np.float64)/10; Sm=np.load(sys.argv[1]).astype(np.float64)/10
lg=lambda m: np.log(np.clip(m,1e-4,1-1e-4)/(1-np.clip(m,1e-4,1-1e-4)))
R=lg(M)-lg(Sm); R=(R-R.T)/2; np.fill_diagonal(R,0)
L=lg(M); L=(L-L.T)/2
print('resid sd', R.std(), 'M logit sd', L.std())
U,s,Vt=np.linalg.svd(R); print('sv', s[:20].round(1))
for k in range(0,12,2):
    u=U[:,k]*s[k]; v=U[:,k+1]*s[k+1]; r=np.hypot(u,v); ang=np.degrees(np.arctan2(v,u))%360
    h,_=np.histogram(ang,bins=36,range=(0,360))
    print('plane',k//2,'sv %.1f %.1f'%(s[k],s[k+1]),'r pctl',np.percentile(r,[10,50,90]).round(3),'ang hist',' '.join(map(str,h)))
    # correlate radius and coords with stats/types
    F={'bst':S.sum(1),'hp':S[:,0],'atk':S[:,1],'def':S[:,2],'spa':S[:,3],'spd':S[:,4],'spe':S[:,5],'dual':(t2>0)*1.}
    for ty in range(1,19): F['ty%d'%ty]=((t1==ty)|(t2==ty))*1.
    cs=[(n,np.corrcoef(f,u)[0,1],np.corrcoef(f,v)[0,1],np.corrcoef(f,r)[0,1]) for n,f in F.items()]
    print('   ', ' '.join('%s:%.2f/%.2f/%.2f'%c for c in cs if max(abs(c[1]),abs(c[2]),abs(c[3]))>0.2))
np.save('../out/t32/svdU.npy',U[:,:20]*s[:20])
