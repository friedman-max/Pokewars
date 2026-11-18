import pandas as pd, numpy as np, torch, sys, time, json, argparse
from feat import *
ap=argparse.ArgumentParser()
ap.add_argument('--D',type=int,default=32); ap.add_argument('--H',type=int,default=256)
ap.add_argument('--ep',type=int,default=40); ap.add_argument('--lr',type=float,default=3e-3)
ap.add_argument('--wd',type=float,default=1e-4); ap.add_argument('--emb',type=int,default=1)
ap.add_argument('--feat',type=int,default=1); ap.add_argument('--seed',type=int,default=0)
ap.add_argument('--full',type=int,default=0); ap.add_argument('--out',default='')
ap.add_argument('--l2e',type=float,default=1e-3); ap.add_argument('--bs',type=int,default=2048)
ap.add_argument('--threads',type=int,default=2); ap.add_argument('--pseudo',default=''); ap.add_argument('--pconf',type=float,default=0.99); ap.add_argument('--keep_held',type=int,default=0); ap.add_argument('--loss',default='bce')
g=ap.parse_args(); torch.set_num_threads(g.threads)
torch.manual_seed(g.seed); np.random.seed(0)
dex,S,t1,t2,hw=species_table(); N=1025
# species features
oh=np.zeros((N,19)); oh[np.arange(N),t1]=1; oh[np.arange(N),t2]=1; oh=oh[:,1:]
sf=np.hstack([S/100,S.sum(1,keepdims=1)/500,np.log1p(hw),oh]).astype(np.float32)
sf=(sf-sf.mean(0))/(sf.std(0)+1e-6)
# pair feature: log2 effectiveness of each of a's type slots on b (2) and b on a(2), plus damage race
L=100; HP=2*S[:,0]+110; At,De,Sa,Sd,Sp=[2*S[:,k]+5 for k in range(1,6)]
def pairf(x,z):
    e1=np.log2(np.maximum(mult(t1[x],t1[z],t2[z]),1/16)); e2=np.where(t2[x]>0,np.log2(np.maximum(mult(t2[x],t1[z],t2[z]),1/16)),e1)
    em=np.maximum(e1,e2)
    ph=np.log(At[x]/De[z]); sp=np.log(Sa[x]/Sd[z])
    r=np.maximum(ph,sp)
    lk=np.log(HP[z])-(r+em*np.log(2))  # log turns-to-KO proxy
    return np.stack([e1,e2,em,ph,sp,r,lk,np.log(Sp[x]/Sp[z])],1).astype(np.float32)
tr=pd.read_csv(os.path.join(ROOT,'data','train.csv')).dropna(subset=['pokemon_id1'])
a=tr.pokemon_id1.values.astype(int)-1; b=tr.pokemon_id2.values.astype(int)-1; y=tr.result.values/10
idx=np.random.permutation(len(a)); va,trn=idx[:15000],idx[15000:]
if g.full: trn=idx
if g.pseudo:  # add confidently pseudo-labeled unlabeled battles (held rows always dropped -> held eval stays clean)
    from pipeline import held
    t0_=pd.read_csv(os.path.join(ROOT,'data','train.csv')); u=t0_[t0_.pokemon_id1.isna()]
    if not g.keep_held: u=u.drop(index=held()[2])
    z=np.load(g.pseudo,allow_pickle=True); pos={n:i for i,n in enumerate(z['names'])}
    ia=np.array([pos[x] for x in u.noisy_image1]); ib=np.array([pos[x] for x in u.noisy_image2])
    ok=np.minimum(z['conf'][ia],z['conf'][ib])>g.pconf
    pa,pb=z['label'][ia][ok],z['label'][ib][ok]; n0=len(a)
    a=np.r_[a,pa]; b=np.r_[b,pb]; y=np.r_[y,u.result.values[ok]/10]
    trn=np.r_[trn,np.arange(n0,len(a))]; print('pseudo rows added',ok.sum(),flush=True)
SF=torch.tensor(sf)
class M(torch.nn.Module):
    def __init__(s):
        super().__init__(); D=g.D
        s.E=torch.nn.Embedding(N,D); torch.nn.init.normal_(s.E.weight,0,.01)
        s.P=torch.nn.Linear(sf.shape[1],D)
        din=2*D+16
        s.f=torch.nn.Sequential(torch.nn.Linear(din,g.H),torch.nn.GELU(),torch.nn.Linear(g.H,g.H),torch.nn.GELU(),torch.nn.Linear(g.H,1))
    def emb(s,i):
        e=0
        if g.emb: e=e+s.E(i)
        if g.feat: e=e+s.P(SF[i])
        return e
    def forward(s,i,j,pij,pji):
        x,z=s.emb(i),s.emb(j)
        if not g.feat: pij=pij*0; pji=pji*0
        return s.f(torch.cat([x,z,pij,pji],1)).squeeze(1)-s.f(torch.cat([z,x,pji,pij],1)).squeeze(1)
m=M(); opt=torch.optim.AdamW(m.parameters(),g.lr,weight_decay=g.wd)
A,B,Y=torch.tensor(a),torch.tensor(b),torch.tensor(y).float()
PAB=torch.tensor(pairf(a,b)); PBA=torch.tensor(pairf(b,a))
steps=g.ep*(len(trn)//g.bs+1)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,g.lr,total_steps=steps)
t0=time.time()
def evalv():
    m.eval()
    with torch.no_grad(): pv=torch.sigmoid(m(A[va],B[va],PAB[va],PBA[va])).numpy()
    m.train(); return np.sqrt(((pv-y[va])**2).mean())*10
for ep in range(g.ep):
    p=torch.tensor(np.random.permutation(trn))
    for k in range(0,len(p),g.bs):
        q=p[k:k+g.bs]
        z=m(A[q],B[q],PAB[q],PBA[q])
        if g.loss=='bce': loss=torch.nn.functional.binary_cross_entropy_with_logits(z,Y[q])
        else: loss=((torch.sigmoid(z)-Y[q])**2).mean()
        if g.emb: loss=loss+g.l2e*m.E(torch.cat([A[q],B[q]])).pow(2).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if ep%5==4 or ep==g.ep-1: print(ep,'val',evalv(),round(time.time()-t0),flush=True)
if g.out:
    torch.save(m.state_dict(),g.out+'.pt')
    # full matrix
    I,J=np.meshgrid(np.arange(N),np.arange(N),indexing='ij'); I=I.ravel(); J=J.ravel()
    out=np.zeros(N*N,np.float32); m.eval()
    with torch.no_grad():
        for k in range(0,N*N,50000):
            ii,jj=I[k:k+50000],J[k:k+50000]
            out[k:k+50000]=torch.sigmoid(m(torch.tensor(ii),torch.tensor(jj),torch.tensor(pairf(ii,jj)),torch.tensor(pairf(jj,ii)))).numpy()*10
    np.save(g.out+'_M.npy',out.reshape(N,N))
