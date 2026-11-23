import numpy as np, pandas as pd
R='/home/user/Pokewars/'
X=np.load(R+'data/images/train_u8.npy',mmap_mode='r'); lab=pd.read_pickle('lab.pkl')
i=lab.i.values.astype(int); c=lab.c.values; o=np.argsort(i); i,c=i[o],c[o]
st={k:[] for k in ['fgq','bgq','sp','sig','fgfrac','fgmed']}
for a in range(0,len(i),20000):
    x=np.asarray(X[i[a:a+20000]]).astype(np.float32).reshape(-1,1024); sp=(x==25)|(x==245)
    xv=np.where(sp,np.nan,x); fgq=np.nanquantile(xv,0.10,1); bgq=np.nanquantile(xv,0.80,1)
    t=(fgq+bgq)/2; fgm=np.nanmedian(np.where(xv<t[:,None],xv,np.nan),1)
    d=np.abs(np.diff(xv.reshape(-1,32,32),axis=2)).reshape(len(x),-1); sig=np.nanmedian(d,1)/0.954
    st['fgq'].append(fgq); st['bgq'].append(bgq); st['sp'].append(sp.mean(1)); st['sig'].append(sig); st['fgfrac'].append(np.nanmean(xv<t[:,None],1)); st['fgmed'].append(fgm)
df=pd.DataFrame({k:np.concatenate(v) for k,v in st.items()}); df['c']=c; df['contrast']=df.bgq-df.fgmed
print('chance eta2 ~ %.4f'%(1024/len(df)))
for k in ['fgmed','bgq','contrast','sp','sig','fgfrac']:
    v=df[k].values; m=df.groupby('c')[k].transform('mean').values; eta=((m-v.mean())**2).sum()/((v-v.mean())**2).sum()
    print(f'{k:9s} eta2 {eta:.4f}  mean {v.mean():.2f} sd {v.std():.2f}')
df.to_pickle('imgstats.pkl')
