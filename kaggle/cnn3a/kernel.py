import os, glob, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image
from multiprocessing import Pool
t0=time.time()
root=[d for d in glob.glob('/kaggle/input/*') if os.path.exists(d+'/train.csv')]
if not root: root=[os.path.dirname(p) for p in glob.glob('/kaggle/input/**/train.csv',recursive=True)]
root=root[0]; print('root',root,flush=True)
ARCH='r18'; os.environ.setdefault('W','64'); EP=int(os.environ.get('EP','120')); SEED=int(os.environ.get('SEED','0'))
tr=pd.read_csv(root+'/train.csv'); te=pd.read_csv(root+'/test.csv')
lab=tr.dropna(subset=['pokemon_id1'])
im=pd.concat([lab[['noisy_image1','pokemon_id1']].set_axis(['i','c'],axis=1),lab[['noisy_image2','pokemon_id2']].set_axis(['i','c'],axis=1)]).drop_duplicates('i').reset_index(drop=True)
im['c']=im.c.astype(int)-1
allimg=pd.unique(pd.concat([tr.noisy_image1,tr.noisy_image2]))
unl=np.array(sorted(set(allimg)-set(im.i)))
tst=np.array(sorted(pd.unique(pd.concat([te.noisy_image1,te.noisy_image2]))))
IDX={}
for dp,dn,fn in os.walk('/kaggle/input'):
    for f in fn:
        if f.endswith('.png'): IDX.setdefault(f,os.path.join(dp,f))
print('indexed pngs',len(IDX),time.time()-t0,flush=True)
def ld(p): return np.array(Image.open(IDX[os.path.basename(p)]).convert('L'),dtype=np.uint8)
with Pool(8) as pool:
    XL=np.stack(pool.map(ld,im.i.values,chunksize=512)); XU=np.stack(pool.map(ld,unl,chunksize=512)); XT=np.stack(pool.map(ld,tst,chunksize=512))
print('loaded',XL.shape,XU.shape,XT.shape,time.time()-t0,flush=True)
yL=im.c.values
rng=np.random.RandomState(0)
va=np.concatenate([rng.permutation(np.where(yL==c)[0])[:7] for c in range(1025)])
trn=np.setdiff1d(np.arange(len(yL)),va)
pp=glob.glob('/kaggle/input/**/pseudo_labels.csv',recursive=True); print('pseudo',pp,flush=True)
ps=pd.read_csv(pp[0]); upos={n:i for i,n in enumerate(unl)}; tpos={n:i for i,n in enumerate(tst)}
iu=ps.name.isin(upos); it=ps.name.isin(tpos); nL=len(XL)
XP=np.concatenate([XU[[upos[n] for n in ps.name[iu]]],XT[[tpos[n] for n in ps.name[it]]]])
yP=np.concatenate([ps.label.values[iu],ps.label.values[it]]); print('pseudo unl',iu.sum(),'test',it.sum(),flush=True)
XL=np.concatenate([XL,XP]); yL=np.concatenate([yL,yP]); trn=np.concatenate([trn,nL+np.arange(len(XP))]); del XP
print('train size with pseudo',len(trn),flush=True)
dev='cuda'
torch.manual_seed(SEED)
def bn(c): return nn.BatchNorm2d(c)
class Block(nn.Module):
    def __init__(s,i,o,st):
        super().__init__(); s.c1=nn.Conv2d(i,o,3,st,1,bias=False); s.b1=bn(o); s.c2=nn.Conv2d(o,o,3,1,1,bias=False); s.b2=bn(o)
        s.sh=nn.Sequential() if st==1 and i==o else nn.Sequential(nn.Conv2d(i,o,1,st,bias=False),bn(o))
    def forward(s,x): return F.relu(s.b2(s.c2(F.relu(s.b1(s.c1(x)))))+s.sh(x))
class Net(nn.Module):
    def __init__(s,w=64,nb=(2,2,2,2)):
        super().__init__(); s.stem=nn.Sequential(nn.Conv2d(1,w,3,1,1,bias=False),bn(w),nn.ReLU())
        L=[];i=w
        for k,n in enumerate(nb):
            o=w*2**k
            for j in range(n): L.append(Block(i,o,2 if (j==0 and k>0) else 1)); i=o
        s.L=nn.Sequential(*L); s.fc=nn.Linear(i,1025); s.dp=nn.Dropout(0.2)
    def forward(s,x): return s.fc(s.dp(F.adaptive_avg_pool2d(s.L(s.stem(x)),1).flatten(1)))
net=Net(int(os.environ.get('W','64'))).to(dev).to(memory_format=torch.channels_last)
XLg=torch.tensor(XL).to(dev); yg=torch.tensor(yL).to(dev)
def aug(x):
    B=x.shape[0]; x=x.float()/255.
    ang=(torch.rand(B,device=dev)-.5)*2*0.26; sc=1+(torch.rand(B,device=dev)-.5)*0.3
    tx=(torch.rand(B,device=dev)-.5)*0.25; ty=(torch.rand(B,device=dev)-.5)*0.25
    fl=torch.where(torch.rand(B,device=dev)<.5,-1.,1.)
    th=torch.zeros(B,2,3,device=dev)
    th[:,0,0]=torch.cos(ang)/sc*fl; th[:,0,1]=-torch.sin(ang)/sc; th[:,1,0]=torch.sin(ang)/sc*fl; th[:,1,1]=torch.cos(ang)/sc; th[:,0,2]=tx; th[:,1,2]=ty
    x=x[:,None]
    g=F.affine_grid(th,x.shape,align_corners=False); bgv=x.flatten(1).median(1).values[:,None,None,None]
    x=F.grid_sample(x-bgv,g,align_corners=False,padding_mode='zeros')+bgv
    x=x+torch.randn_like(x)*0.03*torch.rand(B,1,1,1,device=dev)
    return (x-0.7)/0.25
def tta(x,ang,sc):
    B=x.shape[0]; th=torch.zeros(B,2,3,device=dev,dtype=x.dtype); c,sn=np.cos(ang)/sc,np.sin(ang)/sc
    th[:,0,0]=c; th[:,0,1]=-sn; th[:,1,0]=sn; th[:,1,1]=c
    g=F.affine_grid(th,x.shape,align_corners=False); bgv=x.flatten(1).median(1).values[:,None,None,None]
    return (F.grid_sample(x-bgv,g,align_corners=False,padding_mode='zeros')+bgv).contiguous(memory_format=torch.channels_last)
def prep(x): return (x.float()[:,None]/255.-0.7)/0.25
BS=256; steps=EP*(len(trn)//BS)
opt=torch.optim.SGD(net.parameters(),lr=0.1,momentum=0.9,weight_decay=5e-4,nesterov=True)
sch=torch.optim.lr_scheduler.OneCycleLR(opt,0.2,total_steps=steps,pct_start=0.15)
scaler=torch.cuda.amp.GradScaler()
def predict(X):
    net.eval(); out=[]
    with torch.no_grad(), torch.autocast('cuda',dtype=torch.float16):
        for k in range(0,len(X),1024):
            x=prep(torch.tensor(X[k:k+1024]).to(dev)).contiguous(memory_format=torch.channels_last)
            lo=0; nv=0
            for ang,sc in [(0,1),(0.12,1),(-0.12,1),(0,0.9),(0,1.1)]:
                xv=x if (ang==0 and sc==1) else tta(x,ang,sc)
                for v in (xv,torch.flip(xv,[3])): lo=lo+net(v).float().log_softmax(1); nv+=1
            out.append((lo/nv).log_softmax(1).cpu())
    net.train(); return torch.cat(out).numpy()
step=0
for ep in range(EP):
    perm=torch.tensor(np.random.permutation(trn),device=dev)
    for k in range(0,len(perm)-BS+1,BS):
        q=perm[k:k+BS]; x=aug(XLg[q]).contiguous(memory_format=torch.channels_last); yy=yg[q]
        # cutmix-lite: mixup 50% of batches
        with torch.autocast('cuda',dtype=torch.float16):
            if np.random.rand()<0.5:
                lam=np.random.beta(1,1); pi=torch.randperm(BS,device=dev)
                x=lam*x+(1-lam)*x[pi]; o=net(x); loss=lam*F.cross_entropy(o,yy,label_smoothing=0.1)+(1-lam)*F.cross_entropy(o,yy[pi],label_smoothing=0.1)
            else:
                loss=F.cross_entropy(net(x),yy,label_smoothing=0.1)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step()
    if ep%5==4 or ep==EP-1:
        pv=predict(XL[va]); print(ep,'val acc',(pv.argmax(1)==yL[va]).mean(),'loss',float(loss),round(time.time()-t0),flush=True)
pv=predict(XL[va]); np.save('val_logp.npy',pv.astype(np.float16)); np.save('val_y.npy',yL[va])
def topk(P,k=32):
    I=np.argpartition(-P,k,1)[:,:k]; V=np.take_along_axis(P,I,1); o=np.argsort(-V,1)
    return np.take_along_axis(I,o,1).astype(np.int16),np.take_along_axis(V,o,1).astype(np.float16)
for nm,X in [('test',XT),('unl',XU)]:
    I,V=topk(predict(X)); np.savez_compressed(nm+'_top32.npz',idx=I,logp=V)
pd.Series(tst).to_csv('test_names.csv',index=False); pd.Series(unl).to_csv('unl_names.csv',index=False)
torch.save(net.state_dict(),'net.pt'); print('done',time.time()-t0)
