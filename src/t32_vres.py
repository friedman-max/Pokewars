import sys; sys.path.insert(0,'.')
from t23_base import *
a,b,y=labeled()
idx=np.random.RandomState(0).permutation(len(a)); va=idx[:15000]
A,B,Y=a[va],b[va],y[va]*10
p=np.load(sys.argv[1]); print('rmse', np.sqrt(np.mean((p-Y)**2)))
nv=Y/10*(1-Y/10)/1024*100
# use p for expected noise var
nv=p/10*(1-p/10)/1024*100
print('noise-floor est', np.sqrt(nv.mean()))
sim=np.load('../out/t32/w2_lab.npy')[va]*10
cnt=np.bincount(np.r_[a,b],minlength=1025)
e2=(p-Y)**2-nv
def grp(nm,key,bins):
    for lo,hi in bins:
        m=(key>=lo)&(key<hi)
        if m.sum(): print('%s [%g,%g) n %5d rmse %.4f excess-mse %.4f share %.3f'%(nm,lo,hi,m.sum(),np.sqrt(np.mean((p[m]-Y[m])**2)),e2[m].mean(), e2[m].sum()/e2.sum()))
grp('y',Y,[(0,.01),(.01,1),(1,3),(3,7),(7,9),(9,9.99),(9.99,11)])
grp('p',p,[(0,.01),(.01,1),(1,3),(3,7),(7,9),(9,9.99),(9.99,11)])
grp('|sim-p|',np.abs(sim-p),[(0,.5),(.5,1),(1,2),(2,4),(4,11)])
d=(HID[B]-HID[A])%5; grp('d',d,[(0,1),(1,2),(2,3),(3,4),(4,5)])
