import numpy as np, pandas as pd
from scipy import ndimage as nd
R='/home/user/Pokewars/'
X=np.load(R+'data/images/train_u8.npy',mmap_mode='r')
names=[l.strip() for l in open(R+'data/images/train_names.txt')]
pos={n:i for i,n in enumerate(names)}
tr=pd.read_csv(R+'data/train.csv'); lab=tr.dropna(subset=['pokemon_id1'])
L=pd.concat([pd.DataFrame({'n':lab.noisy_image1,'c':lab.pokemon_id1}),pd.DataFrame({'n':lab.noisy_image2,'c':lab.pokemon_id2})]).drop_duplicates('n')
L['n']=L.n.str.replace('images/train/','')
L['i']=L.n.map(pos); print(len(L), L.i.isna().sum(), L.c.value_counts().describe())
rng=np.random.RandomState(0); S=L.sample(3000,random_state=0)
res=[]
for i in S.i.values.astype(int):
    x=np.asarray(X[i]).astype(float); sp=(x==25)|(x==245)
    xm=nd.median_filter(x,3)
    # otsu
    h=xm[~sp]; best=None
    for t in range(40,240,2):
        a=h[h<t];b=h[h>=t]
        if len(a)<10 or len(b)<10: continue
        v=len(a)*a.var()+len(b)*b.var()
        if best is None or v<best[0]: best=(v,t)
    t=best[1]; fg=xm<t
    fi=nd.binary_erosion(fg,iterations=2)&~sp; bi=nd.binary_erosion(~fg,iterations=2)&~sp
    if fi.sum()<20 or bi.sum()<20: continue
    res.append((x[fi].std(),x[bi].std(),x[fi].mean(),x[bi].mean(),fi.sum()))
r=np.array(res); print('n',len(r)); print('fg std med %.1f bg std med %.1f ratio med %.3f q10 %.3f q90 %.3f'%(np.median(r[:,0]),np.median(r[:,1]),np.median(r[:,0]/r[:,1]),*np.quantile(r[:,0]/r[:,1],[.1,.9])))
print('fg mean %.1f bg mean %.1f'%(np.median(r[:,2]),np.median(r[:,3])))
