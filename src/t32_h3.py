import sys; sys.path.insert(0,'.')
from t23_base import *
from sklearn.mixture import GaussianMixture as GM
tag='_tr' if len(sys.argv)>2 else ''
c=np.load('../out/t32/strres_lab%s.npy'%tag)
g=GM(3,n_init=5,random_state=0).fit(c[:,None]); o=np.argsort(g.means_.ravel()); lab=np.argsort(o)[g.predict(c[:,None])]
pp=g.predict_proba(c[:,None])[:,o]
print('counts', np.bincount(lab), 'ambiguous(<0.9)', (pp.max(1)<0.9).sum())
np.save('../out/t32/h3_init%s.npy'%tag,lab)
a,b,y=labeled(); sim=np.load(sys.argv[1])
lg=lambda m: np.log(np.clip(m,1e-3,1-1e-3)/(1-np.clip(m,1e-3,1-1e-3)))
m=(y>0.02)&(y<0.98)&(sim>0.02)&(sim<0.98); r=lg(y)-lg(sim)
T=np.zeros((3,3)); Nn=np.zeros((3,3))
for i in range(3):
    for j in range(3):
        s=m&(lab[a]==i)&(lab[b]==j); T[i,j]=r[s].mean(); Nn[i,j]=s.sum()
print(T.round(3)); print(Nn)
# winner-accuracy shift: rows where sim wrong
w=(np.abs(y-0.5)>0.1)
for i in range(3):
    for j in range(3):
        s=w&(lab[a]==i)&(lab[b]==j); print(i,j,'acc %.4f'%np.mean((sim[s]>.5)==(y[s]>.5)), end='; ')
print()
# relation with hidden5 class & class id mod
print(pd.crosstab(lab,HID))
print('cls mod3', pd.crosstab(lab, np.arange(1025)%3).values.tolist())
