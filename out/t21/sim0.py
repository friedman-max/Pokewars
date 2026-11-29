import sys,os; sys.path.insert(0,'/home/user/Pokewars/src')
import numpy as np, pandas as pd
from feat import *
dex,S,t1,t2,hw=species_table()
tr=pd.read_csv(os.path.join(ROOT,'data','train.csv')).dropna(subset=['pokemon_id1'])
a=tr.pokemon_id1.values.astype(int)-1; b=tr.pokemon_id2.values.astype(int)-1; y=tr.result.values/10
HP=2*S[:,0]+110; At,De,Sa,Sd,Sp=[2*S[:,k]+5 for k in range(1,6)]
def eff(x,z):
    e1=mult(t1[x],t1[z],t2[z]); e2=np.where(t2[x]>0,mult(t2[x],t1[z],t2[z]),0)
    return e1,e2
def dmg(x,z,P=80,stab=1.5):
    e1,e2=eff(x,z); best=0
    out=[]
    for A,D in ((At[x],De[z]),(Sa[x],Sd[z])):
        base=(42*P*A/D/50+2)
        out.append(base*stab*np.maximum(e1,e2))
    return np.maximum(*out)
for P in (60,80,100):
    da=dmg(a,b,P); db=dmg(b,a,P)
    ra=np.ceil(HP[b]/np.maximum(da*0.925,1e-9)); rb=np.ceil(HP[a]/np.maximum(db*0.925,1e-9))
    fa=Sp[a]>Sp[b]; tie=Sp[a]==Sp[b]
    win=np.where(ra<rb,1,np.where(ra>rb,0,np.where(fa,1,np.where(tie,.5,0))))
    print(P,'det acc (y>.5)', np.mean((y>0.5)==(win>0.5)), 'rmse', np.sqrt(np.mean((win-y)**2))*10)
    # continuous
    import numpy.linalg as la
