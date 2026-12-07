import sys; sys.path.insert(0,'.')
from t23_base import *
a,b,y=labeled(); sim=np.load(sys.argv[1])
lg=lambda m: np.log(np.clip(m,1e-3,1-1e-3)/(1-np.clip(m,1e-3,1-1e-3)))
m=(y>0.02)&(y<0.98)&(sim>0.02)&(sim<0.98)
if len(sys.argv)>2: vm=np.zeros(len(a),bool); vm[np.random.RandomState(0).permutation(len(a))[:15000]]=True; m&=~vm; print('excluding val rows')
r=lg(y)-lg(sim)
# least squares c_a - c_b = r via iterative
c=np.zeros(1025)
for it in range(50):
    res=r-(c[a]-c[b])
    num=np.bincount(a[m],res[m],1025)-np.bincount(b[m],res[m],1025); den=np.bincount(a[m],minlength=1025)+np.bincount(b[m],minlength=1025)
    c+=num/np.maximum(den,1)*0.9; c-=c.mean()
print('n used',m.sum(),'c sd',c.std(), 'resid sd', r[m].std(), '->', (r-(c[a]-c[b]))[m].std())
h,e=np.histogram(c,bins=30); print(h); print(e.round(2))
c2=np.load('../out/t32/strres.npy'); print('corr with M-based', np.corrcoef(c,c2)[0,1])
for k in range(5): print('hid',k, c[HID==k].mean().round(3), c[HID==k].std().round(3))
np.save('../out/t32/strres_lab%s.npy'%('_tr' if len(sys.argv)>2 else ''),c)
