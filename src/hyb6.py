"""hyb6 (t25): hyb5 + --simM2 FILE (second sim matrix, e.g. per-species sim, full fit) + --simO2 FILE (per-labeled-row
out-of-fold predictions (0-1) of that sim, t25 K-fold fits; replaces the matrix feature on labeled rows to avoid leakage)
+ --pexp K: pseudo rows expanded over the top-K x top-K identity pairs of --ptop FILE (v3 top32 posteriors), weight p1*p2
(kept if > --pmin); replaces the conf>pconf hard pseudo labels (EM-style expected loss).
hyb5 (t23): hyb4 + --simM FILE (t23 generator-sim matrix, 0-10 scale): logit(simM[x,z]) as pair feature (--simf2 1)
and/or as an additive logit offset (--simres w: model logit = w*logit(sim) + f(i,j)-f(j,i), learns a residual).
hyb4 (t22): hyb3 + --hid FILE (hidden 5-class cyclic factor, out/t22/hidden5*.npy; adds class one-hot to species
features and one-hot of (h_z-h_x)%5 to pair features) + --simf 1 (stats/types duel-sim features with the hidden
1.6x multiplier: log damage fraction per turn, log turns-to-KO, deterministic win) + --hsf 0/1 (class one-hot in sf).
hyb3 (t21): hyb2 + --effv 1 (18-dim log2 type-effectiveness of every attack type vs the defender, both directions) + --dev cuda.
hyb2 doc:
 --pw W       weight of pseudo rows (default 1)
 --wconf 1    weight pseudo rows by min(conf1,conf2) (use with lower --pconf)
 --loss bce|mse
 --drop p     dropout in MLP
 --rank R     add low-rank bilinear antisymmetric pair term e_i^T (U V^T - V U^T) e_j
 --clip C     grad-norm clipping
 --ls 1       smooth targets (y*2048+.5)/2049 (bounded logits; results are wins/2048)
 --savev F    save val predictions (non-full) to F.npy for ensemble/blend measurement
Note: the model logit is f(i,j)-f(j,i), so M[i,j]+M[j,i]=10 holds exactly by construction."""
import pandas as pd, numpy as np, torch, sys, time, json, argparse, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from feat import *
ap=argparse.ArgumentParser()
ap.add_argument('--D',type=int,default=64); ap.add_argument('--H',type=int,default=384)
ap.add_argument('--ep',type=int,default=60); ap.add_argument('--lr',type=float,default=3e-3)
ap.add_argument('--wd',type=float,default=1e-4); ap.add_argument('--seed',type=int,default=0)
ap.add_argument('--full',type=int,default=0); ap.add_argument('--out',default='')
ap.add_argument('--l2e',type=float,default=1e-3); ap.add_argument('--bs',type=int,default=2048)
ap.add_argument('--threads',type=int,default=2); ap.add_argument('--pseudo',default=''); ap.add_argument('--pconf',type=float,default=0.99)
ap.add_argument('--keep_held',type=int,default=0); ap.add_argument('--loss',default='bce')
ap.add_argument('--pw',type=float,default=1.0); ap.add_argument('--wconf',type=int,default=0)
ap.add_argument('--drop',type=float,default=0.0); ap.add_argument('--rank',type=int,default=0)
ap.add_argument('--layers',type=int,default=2); ap.add_argument('--savev',default=''); ap.add_argument('--clip',type=float,default=0); ap.add_argument('--ls',type=int,default=0)
ap.add_argument('--effv',type=int,default=0); ap.add_argument('--hid',default=''); ap.add_argument('--simf',type=int,default=0); ap.add_argument('--hsf',type=int,default=1); ap.add_argument('--dev',default='cpu')
ap.add_argument('--simM',default=''); ap.add_argument('--simf2',type=int,default=1); ap.add_argument('--simres',type=float,default=0)
ap.add_argument('--simM2',default=''); ap.add_argument('--simO2',default=''); ap.add_argument('--pexp',type=int,default=0); ap.add_argument('--ptop',default=''); ap.add_argument('--pmin',type=float,default=0.01)
g=ap.parse_args(); torch.set_num_threads(g.threads)
SIM=None
if g.simM:
    _m=np.clip(np.load(g.simM).astype(np.float64)/10,1e-4,1-1e-4); SIM=np.log(_m/(1-_m)); SIM=((SIM-SIM.T)/2).astype(np.float32)
SIM2=None
if g.simM2:
    _m=np.clip(np.load(g.simM2).astype(np.float64)/10,1e-4,1-1e-4); SIM2=np.log(_m/(1-_m)); SIM2=((SIM2-SIM2.T)/2).astype(np.float32)
torch.manual_seed(g.seed); np.random.seed(0)
dex,S,t1,t2,hw=species_table(); N=1025
oh=np.zeros((N,19)); oh[np.arange(N),t1]=1; oh[np.arange(N),t2]=1; oh=oh[:,1:]
sf=np.hstack([S/100,S.sum(1,keepdims=1)/500,np.log1p(hw),oh]).astype(np.float32)
HID=np.load(g.hid) if g.hid else None
if HID is not None and g.hsf: sf=np.hstack([sf,np.eye(5)[HID]]).astype(np.float32)
sf=(sf-sf.mean(0))/(sf.std(0)+1e-6)
HP3=np.floor((2*S[:,0]+31))+110; St3=[np.floor(2*S[:,k]+31)+5 for k in range(1,6)]
L=100; HP=2*S[:,0]+110; At,De,Sa,Sd,Sp=[2*S[:,k]+5 for k in range(1,6)]
def pairf(x,z):
    e1=np.log2(np.maximum(mult(t1[x],t1[z],t2[z]),1/16)); e2=np.where(t2[x]>0,np.log2(np.maximum(mult(t2[x],t1[z],t2[z]),1/16)),e1)
    em=np.maximum(e1,e2)
    ph=np.log(At[x]/De[z]); sp=np.log(Sa[x]/Sd[z])
    r=np.maximum(ph,sp)
    lk=np.log(HP[z])-(r+em*np.log(2))
    o=[e1,e2,em,ph,sp,r,lk,np.log(Sp[x]/Sp[z])]
    if g.effv: o+=list(np.log2(np.maximum(E[1:,t1[z]]*E[1:,t2[z]],1/16)))
    if HID is not None:
        d=(HID[z]-HID[x])%5; o+=list(np.eye(5)[d].T)
        if g.simf:
            hm=np.choose(d,[1,1.6,1.6,1/1.6,1/1.6])
            A3,D3,SA3,SD3,SP3=St3
            e=np.maximum(mult(t1[x],t1[z],t2[z]),np.where(t2[x]>0,mult(t2[x],t1[z],t2[z]),0))
            dm=np.maximum(42*30*A3[x]/D3[z]/50+2,42*30*SA3[x]/SD3[z]/50+2)*e*hm*0.925
            fr=np.maximum(dm/HP3[z],1e-4); n=np.ceil(1/fr)
            o+=[np.log(fr),np.log(n),np.log(hm)]
    if SIM is not None and g.simf2: o+=[SIM[x,z]/4]
    if SIM2 is not None: o+=[SIM2[x,z]/4]
    return np.stack(o,1).astype(np.float32)
NPF=8+18*g.effv+(5+3*g.simf if g.hid else 0)+(1 if (g.simM and g.simf2) else 0)+(1 if g.simM2 else 0)
tr=pd.read_csv(os.path.join(ROOT,'data','train.csv')).dropna(subset=['pokemon_id1'])
a=tr.pokemon_id1.values.astype(int)-1; b=tr.pokemon_id2.values.astype(int)-1; y=tr.result.values/10
idx=np.random.permutation(len(a)); va,trn=idx[:15000],idx[15000:]
if g.full: trn=idx
w=np.ones(len(a))
if g.pseudo:
    try: from pipeline import held
    except ImportError: held=lambda: (None,None,np.load(os.path.join(ROOT,'probs','held_index.npz'),allow_pickle=True)['rows'])
    t0_=pd.read_csv(os.path.join(ROOT,'data','train.csv')); u=t0_[t0_.pokemon_id1.isna()]
    if not g.keep_held: u=u.drop(index=held()[2])
    z=np.load(g.ptop if g.pexp else g.pseudo,allow_pickle=True); pos={n:i for i,n in enumerate(z['names'])}
    ia=np.array([pos[x] for x in u.noisy_image1]); ib=np.array([pos[x] for x in u.noisy_image2]); n0=len(a)
    if g.pexp:
        K=g.pexp; ix,pr=z['idx'][:,:K].astype(int),z['prob'][:,:K].astype(np.float64)
        ww=pr[ia][:,:,None]*pr[ib][:,None,:]; rr=np.broadcast_to(np.arange(len(u))[:,None,None],ww.shape)
        PA=np.broadcast_to(ix[ia][:,:,None],ww.shape); PB=np.broadcast_to(ix[ib][:,None,:],ww.shape)
        ok=(ww>g.pmin)&(PA!=PB); pa,pb,wk,rk=PA[ok],PB[ok],ww[ok],rr[ok]
        a=np.r_[a,pa]; b=np.r_[b,pb]; y=np.r_[y,u.result.values[rk]/10]; w=np.r_[w,g.pw*wk]
        ok=np.ones(len(pa),bool)
    else:
        c=np.minimum(z['conf'][ia],z['conf'][ib]); ok=c>g.pconf
        pa,pb=z['label'][ia][ok],z['label'][ib][ok]
        a=np.r_[a,pa]; b=np.r_[b,pb]; y=np.r_[y,u.result.values[ok]/10]
        w=np.r_[w,g.pw*((c[ok] if g.wconf==1 else (z['conf'][ia]*z['conf'][ib])[ok]) if g.wconf else np.ones(ok.sum()))]
    trn=np.r_[trn,np.arange(n0,len(a))]; print('pseudo rows added',ok.sum(),'mean w',w[n0:].mean(),flush=True)
DEV=torch.device(g.dev); SF=torch.tensor(sf).to(DEV)
class Mod(torch.nn.Module):
    def __init__(s):
        super().__init__(); D=g.D
        s.E=torch.nn.Embedding(N,D); torch.nn.init.normal_(s.E.weight,0,.01)
        s.P=torch.nn.Linear(sf.shape[1],D)
        din=2*D+2*NPF; lay=[torch.nn.Linear(din,g.H),torch.nn.GELU()]
        for _ in range(g.layers-1):
            if g.drop: lay.append(torch.nn.Dropout(g.drop))
            lay+=[torch.nn.Linear(g.H,g.H),torch.nn.GELU()]
        lay.append(torch.nn.Linear(g.H,1)); s.f=torch.nn.Sequential(*lay)
        if g.rank:
            s.U=torch.nn.Parameter(torch.randn(D,g.rank)*.01); s.V=torch.nn.Parameter(torch.randn(D,g.rank)*.01)
    def emb(s,i): return s.E(i)+s.P(SF[i])
    def forward(s,i,j,pij,pji):
        x,z=s.emb(i),s.emb(j)
        o=s.f(torch.cat([x,z,pij,pji],1)).squeeze(1)-s.f(torch.cat([z,x,pji,pij],1)).squeeze(1)
        if g.rank: o=o+((x@s.U)*(z@s.V)).sum(1)-((z@s.U)*(x@s.V)).sum(1)
        if g.simres: o=o+g.simres*4*pij[:,-1]
        return o
m=Mod().to(DEV); opt=torch.optim.AdamW(m.parameters(),g.lr,weight_decay=g.wd)
yt=(y*2048+0.5)/2049 if g.ls else y
A,B,Y=torch.tensor(a).to(DEV),torch.tensor(b).to(DEV),torch.tensor(yt).float().to(DEV); W=torch.tensor(w).float().to(DEV)
PAB_=pairf(a,b); PBA_=pairf(b,a)
if g.simO2:
    _o=np.clip(np.load(g.simO2).astype(np.float64),1e-4,1-1e-4); _o=np.log(_o/(1-_o)); nl=len(_o)
    print('simO2: OOF sim on',nl,'labeled rows; corr with full-fit feature',np.corrcoef(_o,PAB_[:nl,-1]*4)[0,1],flush=True)
    PAB_[:nl,-1]=_o/4; PBA_[:nl,-1]=-_o/4
PAB=torch.tensor(PAB_).to(DEV); PBA=torch.tensor(PBA_).to(DEV); del PAB_,PBA_; VA=torch.tensor(va).to(DEV)
steps=g.ep*(len(trn)//g.bs+1)
sched=torch.optim.lr_scheduler.OneCycleLR(opt,g.lr,total_steps=steps)
t0=time.time()
def predv():
    m.eval()
    with torch.no_grad(): pv=torch.sigmoid(m(A[VA],B[VA],PAB[VA],PBA[VA])).cpu().numpy()
    m.train(); return pv
evalv=lambda: np.sqrt(((predv()-y[va])**2).mean())*10
for ep in range(g.ep):
    p=torch.tensor(np.random.permutation(trn)).to(DEV)
    for k in range(0,len(p),g.bs):
        q=p[k:k+g.bs]
        zq=m(A[q],B[q],PAB[q],PBA[q])
        if g.loss=='bce': l=torch.nn.functional.binary_cross_entropy_with_logits(zq,Y[q],reduction='none')
        else: l=(torch.sigmoid(zq)-Y[q])**2
        wq=W[q]; loss=(l*wq).sum()/wq.sum()
        loss=loss+g.l2e*m.E(torch.cat([A[q],B[q]])).pow(2).sum(1).mean()
        opt.zero_grad(); loss.backward()
        if g.clip: torch.nn.utils.clip_grad_norm_(m.parameters(),g.clip)
        opt.step(); sched.step()
    if ep%10==9 or ep==g.ep-1: print(ep,'val',evalv(),round(time.time()-t0),flush=True)
if g.savev and not g.full: np.save(g.savev+'.npy',predv()*10)
if g.out:
    pass
    I,J=np.meshgrid(np.arange(N),np.arange(N),indexing='ij'); I=I.ravel(); J=J.ravel()
    out=np.zeros(N*N,np.float32); m.eval()
    with torch.no_grad():
        for k in range(0,N*N,50000):
            ii,jj=I[k:k+50000],J[k:k+50000]
            T_=lambda v: torch.tensor(v).to(DEV); out[k:k+50000]=torch.sigmoid(m(T_(ii),T_(jj),T_(pairf(ii,jj)),T_(pairf(jj,ii)))).cpu().numpy()*10
    np.save(g.out+'_M.npy',out.reshape(N,N))
