import numpy as np, pandas as pd
from scipy import ndimage as nd
R='/home/user/Pokewars/'
X=np.load(R+'data/images/train_u8.npy',mmap_mode='r')
names=[l.strip() for l in open(R+'data/images/train_names.txt')]; pos={n:i for i,n in enumerate(names)}
tr=pd.read_csv(R+'data/train.csv'); lab=tr.dropna(subset=['pokemon_id1'])
L=pd.concat([pd.DataFrame({'n':lab.noisy_image1,'c':lab.pokemon_id1}),pd.DataFrame({'n':lab.noisy_image2,'c':lab.pokemon_id2})]).drop_duplicates('n')
L['i']=L.n.str.replace('images/train/','').map(pos); L['c']=L.c.astype(int)-1
L[['i','c']].to_pickle('lab.pkl')
def feat(x):
    x=x.astype(float); sp=(x==25)|(x==245); xm=nd.median_filter(x,3); h=xm[~sp]; best=None
    for t in range(40,240,2):
        a=h[h<t];b=h[h>=t]
        if len(a)<10 or len(b)<10: continue
        v=len(a)*a.var()+len(b)*b.var()
        if best is None or v<best[0]: best=(v,t)
    fg=xm<best[1]; fi=nd.binary_erosion(fg,iterations=1)&~sp
    yy,xx=np.mgrid[:32,:32]; w=fi
    v=x[w]; yc=yy[w]-yy[w].mean(); xc=xx[w]-xx[w].mean()
    return np.corrcoef(v,yc)[0,1], np.corrcoef(v,xc)[0,1], v.std(), w.sum()
for a,b in ((769,992),(236,523),(589,924)):
    for c in (a,b):
        F=np.array([feat(np.asarray(X[i])) for i in L.i[L.c==c].values])
        print(c, 'corr(I,y) mean %.3f sd %.3f | corr(I,x) mean %.3f | |corr y| %.3f  n %d'%(F[:,0].mean(),F[:,0].std(),F[:,1].mean(),np.abs(F[:,0]).mean(),len(F)))
