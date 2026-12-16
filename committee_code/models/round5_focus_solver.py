"""Private Kaggle GPU experiment: ResNet recognition + posterior matchup regression.

The packager prepends provided-data-only matchup checkpoints as PRETRAINED_BLOB.
No credentials, test targets, or leaderboard feedback are included.
"""
from pathlib import Path
import os,io,json,time,math,base64,argparse,copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18
from scipy.special import softmax
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits

SEED=741
PAIR_ALLOWED_MASK=None
PAIR_PRIOR_EPS=0.
OUT=Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('artifacts/gpu_smoke')
OUT.mkdir(exist_ok=True,parents=True)

class Matchup(nn.Module):
    def __init__(self,rank=16,link='sigmoid',symmetric=True):
        super().__init__(); self.rank=rank; self.link=link; self.symmetric=symmetric
        self.bias=nn.Embedding(1026,1)
        if rank: self.u=nn.Embedding(1026,rank);self.v=nn.Embedding(1026,rank)
    def forward(self,a,b):
        z=(self.bias(a)-self.bias(b)).flatten()
        if self.rank:
            z=z+(self.u(a)*self.v(b)).sum(-1)
            if self.symmetric: z=z-(self.u(b)*self.v(a)).sum(-1)
        return 10*torch.sigmoid(z) if self.link=='sigmoid' else 5*(1+torch.erf(z/math.sqrt(2)))

def matchup_matrix(train,checkpoints,device):
    labeled=train.dropna(); pairs=torch.as_tensor(labeled[['pokemon_id1','pokemon_id2']].values.astype('int64'),device=device); y=torch.as_tensor(labeled.result.values,dtype=torch.float32,device=device)
    order=np.random.default_rng(42).permutation(len(labeled)); vi=torch.as_tensor(order[:20000],device=device)
    models=[]; preds=[]; history=[]
    for ck in checkpoints:
        m=Matchup(ck['rank'],ck['link'],ck['symmetric']).to(device);m.load_state_dict(ck['state']);m.eval()
        with torch.no_grad(): p=m(pairs[vi,0],pairs[vi,1]).cpu().numpy()
        preds.append(p);models.append(m);history.append({'rank':ck['rank'],'heldout_identity_rmse':float(np.mean((p-y[vi].cpu().numpy())**2)**.5)})
    P=np.array(preds).T; truth=y[vi].cpu().numpy()
    result=minimize(lambda w:np.mean((P@w-truth)**2),np.ones(len(models))/len(models),bounds=[(0,1)]*len(models),constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],method='SLSQP')
    weights=result.x if result.success else np.ones(len(models))/len(models)
    print('MATCHUP_VALIDATION',json.dumps({'models':history,'weights':weights.tolist(),'ensemble_rmse':float(np.mean((P@weights-truth)**2)**.5)}),flush=True)
    # Refit using all provided identity-labeled matchups. Unlabeled-image outcomes
    # remain excluded and provide independent end-to-end development/audit sets.
    matrices=[]
    for m,w in zip(models,weights):
        if w<.001: continue
        m.train(); opt=torch.optim.Adam(m.parameters(),lr=.003,weight_decay=.0001)
        for ep in range(150):
            opt.zero_grad(set_to_none=True); p=m(pairs[:,0],pairs[:,1]); loss=((p-y)**2).mean();loss.backward();opt.step()
        m.eval();ids=torch.arange(1,1026,device=device)
        with torch.no_grad():
            a=ids[:,None].expand(1025,1025).flatten();b=ids[None,:].expand(1025,1025).flatten();matrices.append(w*m(a,b).reshape(1025,1025).cpu().numpy())
    M=np.sum(matrices,axis=0).astype('float32');np.save(OUT/'matchup_matrix.npy',M)
    (OUT/'matchup_validation.json').write_text(json.dumps({'models':history,'weights':weights.tolist(),'ensemble_rmse':float(np.mean((P@weights-truth)**2)**.5)},indent=2))
    return M

def network():
    m=resnet18(weights=None,zero_init_residual=True,num_classes=1025)
    m.conv1=nn.Conv2d(1,64,3,stride=1,padding=1,bias=False);m.maxpool=nn.Identity()
    return m

def unwrap(model): return model.module if isinstance(model,nn.DataParallel) else model

def augment(x,seed_rng):
    # Light extra affine augmentation fills gaps between the provided noisy views.
    n=len(x);theta=torch.zeros(n,2,3,device=x.device,dtype=x.dtype)
    angle=(torch.rand(n,device=x.device)-.5)*math.pi/6
    scale=.92+.16*torch.rand(n,device=x.device)
    flip=torch.where(torch.rand(n,device=x.device)<.5,-1.,1.)
    theta[:,0,0]=torch.cos(angle)*scale*flip;theta[:,0,1]=-torch.sin(angle)*scale
    theta[:,1,0]=torch.sin(angle)*scale*flip;theta[:,1,1]=torch.cos(angle)*scale
    theta[:,:,2]=(torch.rand(n,2,device=x.device)-.5)*.12
    grid=F.affine_grid(theta,x.shape,align_corners=False)
    return F.grid_sample(x,grid,align_corners=False,padding_mode='border')

@torch.no_grad()
def infer(model,images,indices,device,batch=1024,flip=False):
    model.eval();result=np.empty((len(indices),1025),dtype='float16')
    for k in range(0,len(indices),batch):
        ix=torch.as_tensor(indices[k:k+batch],dtype=torch.long,device=device)
        x=images[ix].float().unsqueeze(1)/127.5-1
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
            logits=model(x)
            if flip: logits=(logits+model(x.flip(-1)))/2
        result[k:k+len(ix)]=logits.float().cpu().numpy().astype('float16')
    return result

def train_vision(images,labels,epochs,device,seed=SEED,batch=512):
    torch.manual_seed(seed);rng=np.random.default_rng(2026)
    known=np.flatnonzero(labels>0);rng.shuffle(known);vi=known[:16000];ti=known[16000:]
    model=network().to(device)
    if device=='cuda' and torch.cuda.device_count()>1: model=nn.DataParallel(model)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    scaler=torch.amp.GradScaler('cuda',enabled=device=='cuda')
    Y=torch.as_tensor(labels.astype('int64')-1,device=device)
    best=0; best_epoch=0; history=[]; start=time.time()
    for ep in range(epochs):
        lr=.002*(.05+.95*(1+math.cos(math.pi*ep/epochs))/2)
        for g in opt.param_groups:g['lr']=lr
        rng.shuffle(ti);model.train();loss_sum=0;correct=0
        for k in range(0,len(ti),batch):
            ix=torch.as_tensor(ti[k:k+batch],device=device);x=images[ix].float().unsqueeze(1)/127.5-1
            x=augment(x,rng)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                pred=model(x);loss=F.cross_entropy(pred,Y[ix],label_smoothing=.01)
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update()
            if scaler.get_scale()<1e-8:raise RuntimeError('Nonfinite gradient persistence')
            loss_sum+=float(loss.detach())*len(ix);correct+=int((pred.argmax(1)==Y[ix]).sum())
        logits=infer(model,images,vi,device,batch=batch)
        acc=float(np.mean(logits.argmax(1)==labels[vi]-1))
        record={'epoch':ep,'train_loss':loss_sum/len(ti),'train_accuracy':correct/len(ti),'validation_accuracy':acc,'seconds':time.time()-start,'lr':lr}
        history.append(record);print('VISION',json.dumps(record),flush=True)
        (OUT/'vision_history.json').write_text(json.dumps(history,indent=2))
        if acc>best:
            best=acc;best_epoch=ep
            torch.save({'state':unwrap(model).state_dict(),'epoch':ep,'accuracy':acc,'seed':seed},OUT/'resnet_best.pt')
        if ep>15 and ep-best_epoch>=10: break
    ck=torch.load(OUT/'resnet_best.pt',map_location=device,weights_only=False);unwrap(model).load_state_dict(ck['state'])
    logits=infer(model,images,vi,device,batch=batch,flip=True)
    np.savez(OUT/'vision_validation.npz',indices=vi,logits=logits,labels=labels[vi])
    return model,history

def posterior(p,q,M,ordered=True):
    if ordered and PAIR_ALLOWED_MASK is not None:
        p=(1-PAIR_PRIOR_EPS)*p+PAIR_PRIOR_EPS/p.shape[1];q=(1-PAIR_PRIOR_EPS)*q+PAIR_PRIOR_EPS/q.shape[1]
        G=PAIR_ALLOWED_MASK;numerator=((p@(M*G))*q).sum(1);denominator=((p@G)*q).sum(1)
        return torch.where(denominator>1e-10,numerator/denominator.clamp_min(1e-20),torch.full_like(denominator,5)).clamp(0,10)
    U=torch.triu(torch.ones_like(M),diagonal=1)
    if ordered:
        numerator=((p@(M*U))*q).sum(1)
        suffix=torch.flip(torch.cumsum(torch.flip(q[:,1:],dims=[1]),dim=1),dims=[1])
        right_tail=F.pad(suffix,(0,1))
        denominator=(p*right_tail).sum(1)
        return torch.where(denominator>1e-10,numerator/denominator.clamp_min(1e-20),torch.full_like(denominator,5)).clamp(0,10)
    return ((p@M)*q).sum(1).clamp(0,10)

def pair_predictions(logits,pair_local,M,temp,ordered,device,batch=1024):
    Mt=torch.as_tensor(M,device=device,dtype=torch.float32);out=[]
    with torch.no_grad():
        for k in range(0,len(pair_local),batch):
            ids=pair_local[k:k+batch]
            p=torch.softmax(torch.as_tensor(logits[ids[:,0]].astype('float32'),device=device)/temp,1)
            q=torch.softmax(torch.as_tensor(logits[ids[:,1]].astype('float32'),device=device)/temp,1)
            out.append(posterior(p,q,Mt,ordered).cpu().numpy())
    return np.concatenate(out)

def end_to_end(model,images,train,train_indices,M,device,batch):
    unknown=np.flatnonzero(train.pokemon_id1.isna().values);rng=np.random.default_rng(31337);rng.shuffle(unknown)
    rows=unknown[:12000];ix=train_indices[rows];flat,inv=np.unique(ix,return_inverse=True);inv=inv.reshape(ix.shape)
    logits=infer(model,images,flat,device,batch=batch,flip=True);np.savez(OUT/'unlabeled_validation_logits.npz',indices=flat,rows=rows,pair_local=inv,logits=logits,y=train.result.values[rows])
    truth=train.result.values[rows];split=6000;results=[]
    for temp in [.5,.7,1.,1.3]:
        for ordered in [False,True]:
            pred=pair_predictions(logits,inv,M,temp,ordered,device,batch)
            dev=float(np.mean((pred[:split]-truth[:split])**2)**.5);audit=float(np.mean((pred[split:]-truth[split:])**2)**.5)
            r={'temperature':temp,'ordered':ordered,'development_rmse':dev,'audit_rmse':audit,'audit_score':100*(1-audit/4.382900214041612)};results.append(r);print('END_TO_END',json.dumps(r),flush=True)
    selected=min(results,key=lambda r:r['development_rmse'])
    (OUT/'end_to_end_validation.json').write_text(json.dumps({'development_rows':split,'audit_rows':len(rows)-split,'results':results,'selected':selected},indent=2))
    return selected

def main(epochs=35,batch=512,smoke=False,export_test=True):
    torch.set_num_threads(4);threadpool_limits(4)
    device='cuda' if torch.cuda.is_available() else 'cpu'
    torch.backends.cudnn.benchmark=device=='cuda'
    print('DEVICE',device,'GPU_COUNT',torch.cuda.device_count(),flush=True)
    if not smoke: assert device=='cuda','This experiment requires a GPU.'
    if Path('/kaggle/input').exists():
        candidates=list(Path('/kaggle/input').rglob('images.npy'));assert len(candidates)==1,candidates;data=candidates[0].parent
    else:data=Path('cache')
    images=np.load(data/'images.npy',mmap_mode='r');labels=np.load(data/'image_labels.npy');train_ix=np.load(data/'train_indices.npy');test_ix=np.load(data/'test_indices.npy')
    if (data/'train.csv').exists():train=pd.read_csv(data/'train.csv');sample=pd.read_csv(data/'sample_submission.csv')
    else:train=pd.read_csv('competition_data/train.csv');sample=pd.read_csv('competition_data/sample_submission.csv')
    if smoke:
        model=network();z=torch.randn(2,1,32,32);p=model(z);assert p.shape==(2,1025);loss=F.cross_entropy(p,torch.tensor([0,1024]));loss.backward()
        M=torch.rand(1025,1025);a=torch.softmax(torch.randn(3,1025),1);b=torch.softmax(torch.randn(3,1025),1);pr=posterior(a,b,M);assert torch.isfinite(pr).all();assert ((pr>=0)&(pr<=10)).all();print('SMOKE PASSED',flush=True);return
    # One uint8 copy on the first GPU removes hundreds of thousands of per-epoch file reads.
    image_gpu=torch.from_numpy(np.array(images)).to(device)
    checkpoints=torch.load(io.BytesIO(base64.b64decode(PRETRAINED_BLOB)),map_location='cpu',weights_only=False)
    M=matchup_matrix(train,checkpoints,device)
    model,history=train_vision(image_gpu,labels,epochs,device,batch=batch)
    selected=end_to_end(model,image_gpu,train,train_ix,M,device,batch)
    if export_test:
        flat,inv=np.unique(test_ix,return_inverse=True);inv=inv.reshape(test_ix.shape)
        logits=infer(model,image_gpu,flat,device,batch=batch,flip=True)
        np.savez(OUT/'test_logits.npz',indices=flat,pair_local=inv,logits=logits)
        prediction=pair_predictions(logits,inv,M,selected['temperature'],selected['ordered'],device,batch)
        sample['result']=prediction
        assert sample.shape==(80000,2) and list(sample.columns)==['row_id','result']
        assert np.isfinite(sample.result).all() and sample.result.between(0,10).all()
        assert sample.row_id.tolist()==[f'test-{i:06d}' for i in range(80000)]
        sample.to_csv(OUT/'submission_resnet_v1.csv',index=False)
        print('SUBMISSION_VALIDATED',sample.shape,'min/max',float(prediction.min()),float(prediction.max()),flush=True)


"""Standard pretrained backbones with grayscale upsampling and RGB normalization."""
from pathlib import Path
import io
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import efficientnet_b0,mobilenet_v3_large

class RGBRecognizer(nn.Module):
    def __init__(self,family='efficient',pretrained=True):
        super().__init__();self.family=family
        if family=='efficient':self.backbone=efficientnet_b0(weights=None);filename='efficientnet_b0_rwightman-7f5810bc.pth'
        elif family=='mobile':self.backbone=mobilenet_v3_large(weights=None);filename='mobilenet_v3_large-5c1a4163.pth'
        else:raise ValueError(family)
        if pretrained:
            options=list(Path('/kaggle/input').rglob(filename)) if Path('/kaggle/input').exists() else [Path(torch.hub.get_dir())/'checkpoints'/filename]
            assert len(options)==1,options
            print('RGB_WEIGHT_READ_START',family,options[0].stat().st_size,flush=True)
            content=options[0].read_bytes();print('RGB_WEIGHT_READ_DONE',family,len(content),flush=True)
            state=torch.load(io.BytesIO(content),map_location='cpu',weights_only=True);print('RGB_WEIGHT_PARSED',family,flush=True)
            self.backbone.load_state_dict(state);print('RGB_WEIGHTS_READY',family,flush=True)
        old=self.backbone.classifier[-1];self.backbone.classifier[-1]=nn.Linear(old.in_features,1025)
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        x=F.interpolate((x+1)/2,size=(96,96),mode='bilinear',align_corners=False)
        return self.backbone((x-self.rgb_mean)/self.rgb_std)

"""Official torchvision pretrained backbones adapted to the supplied images."""
from pathlib import Path
import io
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny,efficientnet_v2_s,swin_t,resnet50

class ModernRecognizer(nn.Module):
    def __init__(self,family='convnext',pretrained=True,size=96):
        super().__init__();self.family=family;self.size=size
        if family=='convnext':self.backbone=convnext_tiny(weights=None);filename='convnext_tiny-983f1562.pth'
        elif family=='efficientv2':self.backbone=efficientnet_v2_s(weights=None);filename='efficientnet_v2_s-dd5fe13b.pth'
        elif family=='swin':self.backbone=swin_t(weights=None);filename='swin_t-704ceda3.pth'
        elif family=='resnet50':self.backbone=resnet50(weights=None);filename='resnet50-11ad3fa6.pth'
        else:raise ValueError(family)
        if pretrained:
            paths=list(Path('/kaggle/input').rglob(filename)) if Path('/kaggle/input').exists() else [Path(torch.hub.get_dir())/'checkpoints'/filename]
            assert len(paths)==1,paths
            self.backbone.load_state_dict(torch.load(io.BytesIO(paths[0].read_bytes()),map_location='cpu',weights_only=True))
        if family=='swin':old=self.backbone.head;self.backbone.head=nn.Linear(old.in_features,1025)
        elif family=='resnet50':old=self.backbone.fc;self.backbone.fc=nn.Linear(old.in_features,1025)
        else:old=self.backbone.classifier[-1];self.backbone.classifier[-1]=nn.Linear(old.in_features,1025)
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        x=F.interpolate((x+1)/2,size=(self.size,self.size),mode='bilinear',align_corners=False)
        return self.backbone((x-self.rgb_mean)/self.rgb_std)
    def head_parameters(self):
        if self.family=='swin':return self.backbone.head.parameters()
        if self.family=='resnet50':return self.backbone.fc.parameters()
        return self.backbone.classifier[-1].parameters()

"""Inference resampling that matches the interpolation used during training."""
import math
import numpy as np
import torch
from torch.nn import functional as F

@torch.no_grad()
def infer_resampled(model,images,indices,device,batch=512,mode='quarter',flip=True):
    model.eval();result=np.empty((len(indices),1025),dtype='float16')
    if mode=='quarter':variants=[(.25,0.),(-.25,0.)]
    elif mode=='rotation':variants=[(0.,math.pi/36),(0.,-math.pi/36)]
    elif mode=='combined':variants=[(.25,0.),(-.25,0.),(0.,math.pi/36),(0.,-math.pi/36)]
    elif mode=='identity':variants=[(0.,0.)]
    else:raise ValueError(mode)
    for start in range(0,len(indices),batch):
        ix=torch.as_tensor(indices[start:start+batch],dtype=torch.long,device=device)
        x=images[ix].float().unsqueeze(1)/127.5-1;total=0
        for shift,angle in variants:
            z=x
            if shift or angle:
                theta=torch.zeros(len(x),2,3,device=device);theta[:,0,0]=math.cos(angle);theta[:,1,1]=math.cos(angle);theta[:,0,1]=-math.sin(angle);theta[:,1,0]=math.sin(angle);theta[:,:,2]=shift/16
                z=F.grid_sample(x,F.affine_grid(theta,x.shape,align_corners=False),align_corners=False,padding_mode='border')
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                logits=model(z).float()
                if flip:logits=(logits+model(z.flip(-1)).float())/2
            total=total+logits
        result[start:start+len(ix)]=(total/len(variants)).cpu().numpy().astype('float16')
    return result

def infer_quarter(model,images,indices,device,batch=512,flip=False):
    return infer_resampled(model,images,indices,device,batch,mode='quarter',flip=flip)

"""Confidence-based distillation, with all evaluation images excluded from training."""
def ssl_network(kind):
    if kind in ['convnext','efficientv2','swin','resnet50']:return ModernRecognizer(kind,pretrained=False,size=128 if kind in ['swin','resnet50'] else 96)
    if kind=='efficient':return RGBRecognizer('efficient',pretrained=False)
    if kind=='mobile':return RGBRecognizer('mobile',pretrained=False)
    if kind=='raw':return network()
    raise ValueError(kind)

def ssl_teacher(worker):
    torch.set_num_threads(4);threadpool_limits(4);torch.cuda.set_device(worker);torch.backends.cudnn.benchmark=False;device='cuda'
    root=Path('/kaggle/input');data=next(root.rglob('images.npy')).parent;config=json.loads(next(root.rglob('ssl_teacher_config.json')).read_text())
    labels=np.load(data/'image_labels.npy');flat=np.flatnonzero(labels<0);images=torch.from_numpy(np.array(np.load(data/'images.npy',mmap_mode='r'))).to(device)
    P=np.zeros((len(flat),1025),dtype='float32')
    for item in config['models']:
        if item['worker']!=worker:continue
        model=ssl_network(item['kind']).to(device);path=next(root.rglob(item['checkpoint']));model.load_state_dict(torch.load(path,map_location=device,weights_only=False)['state'])
        z=infer_resampled(model,images,flat,device,batch=128 if item['kind'] in ['convnext','efficientv2'] else 256,mode=item['mode'],flip=True).astype('float32')
        for v in item['variants']:P+=np.float32(v['weight'])*softmax(z/v['temperature'],axis=1)
        print('SSL_TEACHER_COMPLETE',worker,item['name'],len(flat),flush=True)
        del model,z;torch.cuda.empty_cache()
    np.save(f'/kaggle/working/teacher_part{worker}.npy',P.astype('float16'))
    if worker==0:np.save('/kaggle/working/teacher_indices.npy',flat)

def ssl_pseudolabels():
    torch.set_num_threads(4);threadpool_limits(4)
    root=Path('/kaggle/input');data=next(root.rglob('images.npy')).parent;labels=np.load(data/'image_labels.npy');train=pd.read_csv(data/'train.csv');pairs=np.load(data/'train_indices.npy');test=np.load(data/'test_indices.npy')
    flat=np.load('/kaggle/working/teacher_indices.npy');P=np.load('/kaggle/working/teacher_part0.npy').astype('float32');P+=np.load('/kaggle/working/teacher_part1.npy').astype('float32');P/=P.sum(1,keepdims=True).clip(1e-20)
    prior=P.copy();lookup=np.full(len(labels),-1,dtype='int64');lookup[flat]=np.arange(len(flat))
    unknown=np.flatnonzero(train.pokemon_id1.isna());rng=np.random.default_rng(31337);rng.shuffle(unknown);reserved=np.unique(pairs[unknown[:12000]])
    blocked=np.zeros(len(labels),bool);blocked[reserved]=True;allowed=unknown[~blocked[pairs[unknown]].any(1)];nodes=np.unique(pairs[allowed]);assert not np.intersect1d(nodes,reserved).size
    # Pair novelty and ordering are input-structure constraints; no test outcome is used.
    forbidden_files=list(root.rglob('novelty_forbidden_pairs.npy'));test_allowed=None
    if forbidden_files:
        forbidden=np.load(forbidden_files[0]);test_allowed=np.triu(np.ones((1025,1025),dtype='float32'),k=1);test_allowed[forbidden[:,0],forbidden[:,1]]=0
    for start in range(0,len(test),512):
        ix=lookup[test[start:start+512]];p=prior[ix[:,0]];q=prior[ix[:,1]]
        if test_allowed is None:tail=np.cumsum(q[:,::-1],axis=1)[:,::-1]-q;head=np.cumsum(p,axis=1)-p
        else:tail=q@test_allowed.T;head=p@test_allowed
        a=p*tail;b=q*head;a/=a.sum(1,keepdims=True).clip(1e-20);b/=b.sum(1,keepdims=True).clip(1e-20)
        P[ix[:,0]]=a;P[ix[:,1]]=b
    choice=P.argmax(1);confidence=P.max(1);visual=prior[np.arange(len(flat)),choice]
    keep=(confidence>.995)&(visual>(.05 if test_allowed is not None else .8))&(~blocked[flat]);pseudo=flat[keep];pseudo_y=choice[keep];weights=np.full(len(pseudo),.4,dtype='float32')
    is_test=np.zeros(len(labels),bool);is_test[np.unique(test)]=True;weights[is_test[pseudo]]=.25
    M=np.load(next(root.rglob('ssl_matchup_matrix.npy'))).astype('float32');node_lookup=np.full(len(labels),-1,dtype='int64');node_lookup[nodes]=np.arange(len(nodes))
    known_pairs=train.dropna()[['pokemon_id1','pokemon_id2']].values.astype('int64')-1;known_forbidden=np.zeros((1025,1025),dtype=bool);known_forbidden[known_pairs[:,0],known_pairs[:,1]]=True
    graph=infer_graph(np.log(prior[lookup[nodes]].clip(1e-30)),node_lookup[pairs[allowed]],train.result.values[allowed],M,k=24,temperature=1.,sigma=1.,device='cpu',forbidden_mask=known_forbidden if test_allowed is not None else None)
    graph_keep=(graph['confidence']>.995)&(graph['visual_probability']>.05);graph_nodes=nodes[graph_keep];graph_y=graph['labels'][graph_keep]
    Y=np.full(len(labels),-1,dtype='int64');W=np.zeros(len(labels),dtype='float32');Y[pseudo]=pseudo_y;W[pseudo]=weights;Y[graph_nodes]=graph_y;W[graph_nodes]=.5
    selected=np.flatnonzero(Y>=0);assert not np.intersect1d(selected,reserved).size;assert not np.intersect1d(selected,np.flatnonzero(labels>0)).size
    np.savez('/kaggle/working/ssl_pseudolabels.npz',indices=selected,labels=Y[selected],weights=W[selected])
    report={'known_images':int((labels>0).sum()),'pseudo_images':len(selected),'test_pseudo_images':int(is_test[selected].sum()),'graph_pseudo_images':len(graph_nodes),'reserved_images_excluded':len(reserved),'allowed_score_edges':len(allowed),'test_outcomes_used':0,'reserved_local_evaluation_images_used_for_training':0}
    Path('/kaggle/working/pseudolabel_report.json').write_text(json.dumps(report,indent=2));print('SSL_PSEUDO_REPORT',json.dumps(report),flush=True)

def ssl_train(worker,epochs=8,families=('convnext','efficientv2'),batch=128):
    torch.set_num_threads(4);threadpool_limits(4);torch.cuda.set_device(worker);torch.manual_seed(7441+worker);torch.backends.cudnn.benchmark=False;device='cuda'
    global OUT,PAIR_ALLOWED_MASK,PAIR_PRIOR_EPS
    OUT=Path('/kaggle/working')/f'model{worker}';OUT.mkdir(exist_ok=True,parents=True);root=Path('/kaggle/input');data=next(root.rglob('images.npy')).parent
    config=json.loads(next(root.rglob('ssl_teacher_config.json')).read_text());kind=families[worker];initial=config['students'][kind]
    if config.get('pair_constraints'):
        settings=config['pair_constraints'];PAIR_ALLOWED_MASK=torch.as_tensor(np.load(next(root.rglob(settings['mask_file']))),device=device,dtype=torch.float32);PAIR_PRIOR_EPS=settings['epsilon']
    model=ssl_network(kind).to(device);model.load_state_dict(torch.load(next(root.rglob(initial)),map_location=device,weights_only=False)['state'])
    images=torch.from_numpy(np.array(np.load(data/'images.npy',mmap_mode='r'))).to(device);labels=np.load(data/'image_labels.npy');pairs=np.load(data/'train_indices.npy');test=np.load(data/'test_indices.npy');train=pd.read_csv(data/'train.csv');sample=pd.read_csv(data/'sample_submission.csv');M=np.load(next(root.rglob('ssl_matchup_matrix.npy'))).astype('float32')
    pseudo_path=Path('/kaggle/working/ssl_pseudolabels.npz')
    if not pseudo_path.exists():pseudo_path=next(root.rglob('ssl_pseudolabels.npz'))
    pseudo=np.load(pseudo_path);known=np.flatnonzero(labels>0);ids=np.r_[known,pseudo['indices']];Y=torch.as_tensor(labels.astype('int64')-1,device=device);weights=torch.ones(len(labels),device=device);Y[torch.as_tensor(pseudo['indices'],device=device)]=torch.as_tensor(pseudo['labels'],device=device);weights[torch.as_tensor(pseudo['indices'],device=device)]=torch.as_tensor(pseudo['weights'],device=device)
    unknown=np.flatnonzero(train.pokemon_id1.isna());rng=np.random.default_rng(31337);rng.shuffle(unknown);rows=unknown[:12000];assert not np.intersect1d(ids,np.unique(pairs[rows])).size
    devflat,devinv=np.unique(pairs[rows[:6000]],return_inverse=True);devinv=devinv.reshape(-1,2);truth=train.result.values[rows[:6000]];best={'development_rmse':float('inf')};history=[]
    def evaluate(current,epoch,modes):
        nonlocal best
        for mode in modes:
            z=infer_resampled(current,images,devflat,device,batch=128,mode=mode,flip=True)
            for temp in [.5,.7,.9,1.1]:
                pred=pair_predictions(z,devinv,M,temp,True,device,512);rec={'epoch':epoch,'mode':mode,'temperature':temp,'ordered':True,'development_rmse':float(np.mean((pred-truth)**2)**.5)};history.append(rec)
                if rec['development_rmse']<best['development_rmse']:
                    best=rec.copy();torch.save({'state':current.state_dict(),'selection':best,'kind':kind},OUT/'ssl_best.pt')
            print('SSL_SELECTION',worker,json.dumps(best),flush=True)
        (OUT/'development_history.json').write_text(json.dumps(history,indent=2))
    evaluate(model,-1,['identity','quarter']);averaged=copy.deepcopy(model).eval();cur=model.state_dict();avg=averaged.state_dict();names=[n for n in avg if avg[n].is_floating_point()];av=[avg[n] for n in names];cv=[cur[n] for n in names]
    head=list(model.head_parameters());head_ids={id(p) for p in head};opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in head_ids],'multiplier':.5},{'params':head,'multiplier':1.}],lr=.0001,weight_decay=.01);scaler=torch.amp.GradScaler('cuda');start=time.time()
    for epoch in range(epochs):
        rng.shuffle(ids);model.train();correct=0;total=0
        for g in opt.param_groups:g['lr']=.0001*g['multiplier']*(.1+.9*(1+math.cos(math.pi*epoch/epochs))/2)
        for k in range(0,len(ids),batch):
            ix=torch.as_tensor(ids[k:k+batch],device=device);x=images[ix].float().unsqueeze(1)/127.5-1
            # Transfer confident identities to noisier views, retaining raw views.
            noise_limit=torch.where(weights[ix]<1.,.16,.04)[:,None,None,None]
            strong=(augment(x,rng)+torch.randn_like(x)*torch.rand(len(ix),1,1,1,device=device)*noise_limit).clamp(-1,1)
            x=torch.where(torch.rand(len(ix),1,1,1,device=device)<.5,strong,x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):z=model(x);loss=(soft_distill_loss(z,ix)*weights[ix]).mean()
            scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update()
            if scaler.get_scale()<1e-8:raise RuntimeError('Nonfinite gradient persistence')
            with torch.no_grad():
                torch._foreach_mul_(av,.995);torch._foreach_add_(av,cv,alpha=.005)
                for name in avg:
                    if not avg[name].is_floating_point():avg[name].copy_(cur[name])
            correct+=int((z.argmax(1)==Y[ix]).sum());total+=len(ix)
            if k%65536==0:print('SSL_PROGRESS',worker,epoch,k,time.time()-start,flush=True)
        print('SSL_EPOCH',worker,epoch,correct/total,time.time()-start,flush=True);evaluate(averaged,epoch,['identity'] if epoch%4!=3 else ['identity','quarter'])
        if time.time()-start>2.2*3600:print('ROUND3_EXPORT_TIME_GUARD',worker,flush=True);break
    ck=torch.load(OUT/'ssl_best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['state']);best=ck['selection']
    flat,inv=np.unique(pairs[rows],return_inverse=True);inv=inv.reshape(-1,2);z=infer_resampled(model,images,flat,device,batch=128,mode=best['mode'],flip=True);np.savez(OUT/'unlabeled_validation_logits.npz',indices=flat,rows=rows,pair_local=inv,logits=z,y=train.result.values[rows]);pred=pair_predictions(z,inv,M,best['temperature'],True,device,512)
    audit=float(np.mean((pred[6000:]-train.result.values[rows[6000:]])**2)**.5);best.update(audit_rmse=audit,audit_score=100*(1-audit/4.382900214041612));(OUT/'end_to_end_validation.json').write_text(json.dumps({'selected':best},indent=2));print('SSL_AUDIT',worker,json.dumps(best),flush=True)
    flat,inv=np.unique(test,return_inverse=True);inv=inv.reshape(-1,2);z=infer_resampled(model,images,flat,device,batch=128,mode=best['mode'],flip=True);np.savez(OUT/'test_logits.npz',indices=flat,pair_local=inv,logits=z);sample['result']=pair_predictions(z,inv,M,best['temperature'],True,device,512)
    assert len(sample)==80000 and np.isfinite(sample.result).all() and sample.result.between(0,10).all();sample.to_csv(OUT/'submission_ssl.csv',index=False);np.save(OUT/'matchup_matrix.npy',M);print('SSL_SUBMISSION_VALIDATED',worker,flush=True)
    if globals().get('EXPORT_FULL_TRAINING',False):
        flat=np.unique(pairs[unknown]);z=infer_resampled(model,images,flat,device,batch=128,mode=best['mode'],flip=True);np.savez(OUT/'full_training_logits.npz',indices=flat,logits=z);print('FULL_TRAINING_INFERENCE_READY',worker,len(flat),flush=True)

def soft_distill_setup(worker):
    global SOFT_CLASSES,SOFT_PROB
    device='cuda';root=Path('/kaggle/input');data=next(root.rglob('images.npy')).parent;labels=np.load(data/'image_labels.npy');known=np.flatnonzero(labels>0);soft=np.load(next(root.rglob('soft_targets.npz')));n=len(labels);width=soft['classes'].shape[1]
    classes=np.zeros((n,width),dtype='int64');probs=np.zeros((n,width),dtype='float32');classes[known,0]=labels[known]-1;probs[known,0]=1.;classes[soft['indices']]=soft['classes'];probs[soft['indices']]=soft['probabilities'];probs/=probs.sum(1,keepdims=True).clip(1e-20);SOFT_CLASSES=torch.tensor(classes,device=device);SOFT_PROB=torch.tensor(probs,device=device)

def soft_distill_loss(z,ix):
    logp=F.log_softmax(z.float(),dim=1);target=SOFT_PROB[ix];return .99*(-logp.gather(1,SOFT_CLASSES[ix])*target).sum(1)+.01*(-logp.mean(1))


def focused_train(worker):
    global OUT,PAIR_ALLOWED_MASK,PAIR_PRIOR_EPS
    torch.set_num_threads(4);threadpool_limits(4);torch.cuda.set_device(worker);torch.manual_seed(5610+worker);torch.backends.cudnn.benchmark=False;device='cuda';root=Path('/kaggle/input');start=time.time()
    data=next(root.rglob('images.npy')).parent;labels=np.load(data/'image_labels.npy');pairs=np.load(data/'train_indices.npy');train=pd.read_csv(data/'train.csv');images=torch.from_numpy(np.array(np.load(data/'images.npy',mmap_mode='r'))).to(device)
    config=json.loads(next(root.rglob('ssl_teacher_config.json')).read_text());kind=('swin','convnext')[worker];model=ssl_network(kind).to(device);model.load_state_dict(torch.load(next(root.rglob(config['students'][kind])),map_location=device,weights_only=False)['state']);soft_distill_setup(worker)
    PAIR_ALLOWED_MASK=torch.as_tensor(np.load(next(root.rglob(config['pair_constraints']['mask_file']))),device=device,dtype=torch.float32);PAIR_PRIOR_EPS=config['pair_constraints']['epsilon'];M=np.load(next(root.rglob('ssl_matchup_matrix.npy'))).astype('float32')
    unknown=np.flatnonzero(train.pokemon_id1.isna());rng=np.random.default_rng(31337);rng.shuffle(unknown);rows=unknown[:12000];reserved=np.unique(pairs[rows]);flat,inv=np.unique(pairs[rows[:6000]],return_inverse=True);inv=inv.reshape(-1,2);truth=train.result.values[rows[:6000]]
    OUT=Path('/kaggle/working')/f'model{worker}';OUT.mkdir(exist_ok=True,parents=True)
    def evaluate(current):
        z=infer_resampled(current,images,flat,device,batch=128,mode='identity',flip=True);records=[]
        for temperature in [.5,.7,.9,1.1]:
            p=pair_predictions(z,inv,M,temperature,True,device,512);records.append({'temperature':temperature,'development_rmse':float(np.mean((p-truth)**2)**.5)})
        return min(records,key=lambda r:r['development_rmse'])
    baseline=evaluate(model);print('ROUND5_BASELINE',worker,json.dumps(baseline),flush=True)
    known=np.flatnonzero(labels>0);known_labels=labels[known].astype('int64')-1;confidence=np.empty(len(known),dtype='float32');model.eval()
    with torch.no_grad():
        for offset in range(0,len(known),256):
            ix=torch.as_tensor(known[offset:offset+256],device=device);x=images[ix].float().unsqueeze(1)/127.5-1
            with torch.autocast('cuda',dtype=torch.float16):z=model(x).float()
            y=torch.as_tensor(known_labels[offset:offset+len(ix)],device=device);confidence[offset:offset+len(ix)]=torch.softmax(z/.7,1).gather(1,y[:,None]).squeeze(1).cpu().numpy()
            if offset%32768==0:print('ROUND5_KNOWN_CONFIDENCE',worker,offset,len(known),'seconds',time.time()-start,flush=True)
    selected_known=[];hard_rng=np.random.default_rng(5610+worker)
    for cls in range(1025):
        positions=np.flatnonzero(known_labels==cls);assert len(positions)>=56;order=positions[np.argsort(confidence[positions])];selected_known.extend(known[order[:48]]);selected_known.extend(known[hard_rng.choice(order[48:],8,replace=False)])
    selected_known=np.asarray(selected_known,dtype='int64');assert len(np.unique(selected_known))==len(selected_known) and not np.intersect1d(selected_known,reserved).size
    target_data=np.load(next(root.rglob('soft_targets.npz')));pseudo=np.load(next(root.rglob('ssl_pseudolabels.npz')));assert np.array_equal(target_data['indices'],pseudo['indices']);teacher_conf=target_data['probabilities'].astype('float32').max(1)
    requested=np.r_[np.load(next(root.rglob(f'worker{worker}_test_indices.npy'))),np.load(next(root.rglob(f'worker{worker}_full_training_indices.npy')))];keep=np.isin(pseudo['indices'],requested)&(teacher_conf>=.95);pseudo_ix=pseudo['indices'][keep];assert not np.intersect1d(pseudo_ix,reserved).size and not np.intersect1d(pseudo_ix,selected_known).size
    ids=np.r_[selected_known,pseudo_ix];weights=torch.ones(len(labels),device=device);weights[torch.as_tensor(pseudo_ix,device=device)]=torch.as_tensor(pseudo['weights'][keep],device=device);test_nodes=np.unique(np.load(data/'test_indices.npy'));test_mask=np.isin(pseudo_ix,test_nodes);weights[torch.as_tensor(pseudo_ix[test_mask],device=device)]*=1.5
    Y=torch.as_tensor(labels.astype('int64')-1,device=device);Y[torch.as_tensor(pseudo_ix,device=device)]=torch.as_tensor(pseudo['labels'][keep],device=device)
    print('ROUND5_FOCUS_COUNTS',worker,len(selected_known),len(pseudo_ix),int(test_mask.sum()),'seconds',time.time()-start,flush=True)
    averaged=copy.deepcopy(model).eval();cur=model.state_dict();avg=averaged.state_dict();names=[n for n in avg if avg[n].is_floating_point()];av=[avg[n] for n in names];cv=[cur[n] for n in names];head=list(model.head_parameters());head_ids={id(p) for p in head};opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in head_ids],'lr':.000025},{'params':head,'lr':.00005}],weight_decay=.01);scaler=torch.amp.GradScaler('cuda');model.train();rng=np.random.default_rng(5610+worker);rng.shuffle(ids)
    for offset in range(0,len(ids),128):
        if time.time()-start>850:raise RuntimeError('Focused training time budget exceeded')
        ix=torch.as_tensor(ids[offset:offset+128],device=device);x=images[ix].float().unsqueeze(1)/127.5-1;limit=torch.where(weights[ix]<1.,.08,.025)[:,None,None,None];strong=(augment(x,rng)+torch.randn_like(x)*torch.rand(len(ix),1,1,1,device=device)*limit).clamp(-1,1);x=torch.where(torch.rand(len(ix),1,1,1,device=device)<.35,strong,x)
        opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):z=model(x);loss=(soft_distill_loss(z,ix)*weights[ix]).mean()
        scaler.scale(loss).backward();scaler.unscale_(opt);nn.utils.clip_grad_norm_(model.parameters(),5);scaler.step(opt);scaler.update()
        if scaler.get_scale()<1e-8:raise RuntimeError('Persistent nonfinite gradients')
        with torch.no_grad():
            torch._foreach_mul_(av,.995);torch._foreach_add_(av,cv,alpha=.005)
            for name in avg:
                if not avg[name].is_floating_point():avg[name].copy_(cur[name])
        if offset%32768==0:print('ROUND5_TRAIN_PROGRESS',worker,offset,len(ids),'seconds',time.time()-start,flush=True)
    candidate=evaluate(averaged);trained=bool(candidate['development_rmse']<baseline['development_rmse']-1e-4);selection={'trained':trained,'baseline':baseline,'candidate':candidate,'known_hard_images':len(selected_known),'pseudo_images':len(pseudo_ix),'pseudo_test_images':int(test_mask.sum()),'reserved_images_used_for_training':0,'test_outcomes_used':0,'seconds':time.time()-start};(OUT/'focus_selection.json').write_text(json.dumps(selection,indent=2));print('ROUND5_SELECTION',worker,json.dumps(selection),flush=True)
    if not trained:return
    torch.save({'state':averaged.state_dict(),'selection':candidate,'kind':kind},OUT/'focus_best.pt')
    for split in ['unlabeled_validation','test','full_training']:
        if time.time()-start>1050:raise RuntimeError('Focused inference time budget exceeded')
        indices=np.load(next(root.rglob(f'worker{worker}_{split}_indices.npy')));z=infer_resampled(averaged,images,indices,device,batch=128,mode='identity',flip=True);assert np.isfinite(z).all();np.savez(OUT/f'focus_{split}.npz',indices=indices,logits=z);print('ROUND5_EXPORT',worker,split,len(indices),'seconds',time.time()-start,flush=True)
    print('ROUND5_WORKER_COMPLETE',worker,flush=True)

if __name__=='__main__':
    import argparse,subprocess,sys
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args()
    if args.worker is None:
        assert torch.cuda.device_count()>=2,'Two GPUs required';jobs=[subprocess.Popen([sys.executable,__file__,'--worker',str(i)]) for i in range(2)];codes=[job.wait() for job in jobs];assert codes==[0,0],codes
    else:focused_train(args.worker)
