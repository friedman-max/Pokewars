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


"""Official torchvision pretrained backbones adapted to the supplied images."""
from pathlib import Path
import io
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import convnext_tiny,efficientnet_v2_s,swin_t,resnet50,convnext_small,swin_v2_t

class ModernRecognizer(nn.Module):
    def __init__(self,family='convnext',pretrained=True,size=96):
        super().__init__();self.family=family;self.size=size
        if family=='convnextsmall':self.backbone=convnext_small(weights=None);filename='convnext_small-0c510722.pth'
        elif family=='swinv2':self.backbone=swin_v2_t(weights=None);filename='swin_v2_t-b137f0e2.pth'
        elif family=='convnext':self.backbone=convnext_tiny(weights=None);filename='convnext_tiny-983f1562.pth'
        elif family=='efficientv2':self.backbone=efficientnet_v2_s(weights=None);filename='efficientnet_v2_s-dd5fe13b.pth'
        elif family in ['swin','swinv2']:self.backbone=swin_t(weights=None);filename='swin_t-704ceda3.pth'
        elif family=='resnet50':self.backbone=resnet50(weights=None);filename='resnet50-11ad3fa6.pth'
        else:raise ValueError(family)
        if pretrained:
            paths=list(Path('/kaggle/input').rglob(filename)) if Path('/kaggle/input').exists() else [Path(torch.hub.get_dir())/'checkpoints'/filename]
            assert len(paths)==1,paths
            self.backbone.load_state_dict(torch.load(io.BytesIO(paths[0].read_bytes()),map_location='cpu',weights_only=True))
        if family in ['swin','swinv2']:old=self.backbone.head;self.backbone.head=nn.Linear(old.in_features,1025)
        elif family=='resnet50':old=self.backbone.fc;self.backbone.fc=nn.Linear(old.in_features,1025)
        else:old=self.backbone.classifier[-1];self.backbone.classifier[-1]=nn.Linear(old.in_features,1025)
        self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        x=F.interpolate((x+1)/2,size=(self.size,self.size),mode='bilinear',align_corners=False)
        return self.backbone((x-self.rgb_mean)/self.rgb_std)
    def head_parameters(self):
        if self.family in ['swin','swinv2']:return self.backbone.head.parameters()
        if self.family=='resnet50':return self.backbone.fc.parameters()
        return self.backbone.classifier[-1].parameters()


"""Additional pretrained family and a verified half-precision normalization fix."""
import sys,zipfile,tempfile
_original_normalize=F.normalize
def stable_normalize(input,p=2.,dim=1,eps=1e-12,out=None):
    if input.dtype==torch.float16:return _original_normalize(input.float(),p=p,dim=dim,eps=max(eps,1e-6)).to(input.dtype)
    return _original_normalize(input,p=p,dim=dim,eps=eps,out=out)
F.normalize=stable_normalize

class DinoRecognizer(nn.Module):
    def __init__(self,size=112,asset_root=None):
        super().__init__();self.size=size
        asset_root=Path(asset_root) if asset_root is not None else (Path('/kaggle/input') if Path('/kaggle/input').exists() else Path(tempfile.gettempdir())/'pokewars-diverse-assets');archives=list(asset_root.rglob('dinov2_source.zip'))
        if archives:
            vendor=Path('/kaggle/working/dinov2_vendor') if Path('/kaggle/working').exists() else Path(tempfile.gettempdir())/'pokewars-dinov2-smoke'
            if not (vendor/'dinov2/models/vision_transformer.py').exists():
                vendor.mkdir(exist_ok=True,parents=True)
                with zipfile.ZipFile(archives[0]) as bundle:bundle.extractall(vendor)
        else:
            # Kaggle automatically expands uploaded .zip assets into directories.
            sources=[p for p in asset_root.rglob('vision_transformer.py') if p.parent.name=='models' and p.parent.parent.name=='dinov2'];assert len(sources)==1,sources;vendor=sources[0].parents[2]
        if str(vendor) not in sys.path:sys.path.insert(0,str(vendor))
        os.environ['XFORMERS_DISABLED']='1'
        from dinov2.hub.backbones import dinov2_vits14
        self.backbone=dinov2_vits14(pretrained=False);self.backbone.load_state_dict(torch.load(next(asset_root.rglob('dinov2_vits14_pretrain.pth')),map_location='cpu',weights_only=True));self.classifier=nn.Linear(self.backbone.embed_dim,1025);self.register_buffer('rgb_mean',torch.tensor([.485,.456,.406]).view(1,3,1,1));self.register_buffer('rgb_std',torch.tensor([.229,.224,.225]).view(1,3,1,1))
    def forward(self,x):
        x=F.interpolate((x+1)/2,size=(self.size,self.size),mode='bilinear',align_corners=False);return self.classifier(self.backbone((x-self.rgb_mean)/self.rgb_std))
    def head_parameters(self):return self.classifier.parameters()

def diverse_network(family,pretrained=True,size=112):
    return DinoRecognizer(size) if family=='dinov2' else ModernRecognizer(family,pretrained=pretrained,size=size)

def soft_distill_setup(worker):
    global SOFT_CLASSES,SOFT_PROB
    device='cuda';root=Path('/kaggle/input');data=next(root.rglob('images.npy')).parent;labels=np.load(data/'image_labels.npy');known=np.flatnonzero(labels>0);soft=np.load(next(root.rglob('soft_targets.npz')));n=len(labels);width=soft['classes'].shape[1]
    classes=np.zeros((n,width),dtype='int64');probs=np.zeros((n,width),dtype='float32');classes[known,0]=labels[known]-1;probs[known,0]=1.;classes[soft['indices']]=soft['classes'];probs[soft['indices']]=soft['probabilities'];probs/=probs.sum(1,keepdims=True).clip(1e-20);SOFT_CLASSES=torch.tensor(classes,device=device);SOFT_PROB=torch.tensor(probs,device=device)

def soft_distill_loss(z,ix):
    logp=F.log_softmax(z.float(),dim=1);target=SOFT_PROB[ix];return .99*(-logp.gather(1,SOFT_CLASSES[ix])*target).sum(1)+.01*(-logp.mean(1))


"""Larger frozen-pretrained backbone experiment with confidence self-training.

Appended to the established GPU runtime by package_round2_vision.py.
"""
def round2_train(worker,epochs=12,batch=128):
    global OUT,PAIR_ALLOWED_MASK,PAIR_PRIOR_EPS
    assert torch.cuda.is_available() and torch.cuda.device_count()>=2,'Two GPUs required; refusing accidental CPU training'
    torch.cuda.set_device(worker);torch.set_num_threads(4);threadpool_limits(4);torch.manual_seed(12971+worker);device='cuda';torch.backends.cudnn.benchmark=False
    family='dinov2';size=(112,140)[worker];OUT=Path('/kaggle/working')/f'model{worker}';OUT.mkdir(exist_ok=True)
    data=next(Path('/kaggle/input').rglob('images.npy')).parent;assets=next(Path('/kaggle/input').rglob('round2_config.json')).parent
    model=diverse_network(family,pretrained=True,size=size).to(device)
    images=torch.from_numpy(np.array(np.load(data/'images.npy',mmap_mode='r'))).to(device);labels=np.load(data/'image_labels.npy');pairs=np.load(data/'train_indices.npy');test=np.load(data/'test_indices.npy');train=pd.read_csv(data/'train.csv');M=np.load(assets/'round2_matchup_matrix.npy')
    PAIR_ALLOWED_MASK=torch.as_tensor(np.load(assets/'round2_allowed_mask.npy'),device=device,dtype=torch.float32);PAIR_PRIOR_EPS=.0001
    pseudo=np.load(assets/'ssl_pseudolabels.npz');known=np.flatnonzero(labels>0);all_ids=np.r_[known,pseudo['indices']];Y=torch.as_tensor(labels.astype('int64')-1,device=device);weights=torch.ones(len(labels),device=device)
    Y[torch.as_tensor(pseudo['indices'],device=device)]=torch.as_tensor(pseudo['labels'],device=device);weights[torch.as_tensor(pseudo['indices'],device=device)]=torch.as_tensor(pseudo['weights'],device=device)
    unknown=np.flatnonzero(train.pokemon_id1.isna());rng=np.random.default_rng(31337);rng.shuffle(unknown);rows=unknown[:12000];assert not np.intersect1d(all_ids,np.unique(pairs[rows])).size
    devflat,devinv=np.unique(pairs[rows[:6000]],return_inverse=True);devinv=devinv.reshape(-1,2);truth=train.result.values[rows[:6000]]
    head=list(model.head_parameters());head_ids={id(p) for p in head};opt=torch.optim.AdamW([{'params':[p for p in model.parameters() if id(p) not in head_ids],'multiplier':.12 if family=='dinov2' else .3},{'params':head,'multiplier':1.}],lr=.001,weight_decay=.01)
    averaged=copy.deepcopy(model).eval();cur=model.state_dict();avg=averaged.state_dict();names=[n for n in avg if avg[n].is_floating_point()];av=[avg[n] for n in names];cv=[cur[n] for n in names];scaler=torch.amp.GradScaler('cuda');best={'development_rmse':float('inf')};history=[];start=time.time()
    def evaluate(current,epoch):
        nonlocal best
        z=infer(current,images,devflat,device,batch=128,flip=True)
        for temperature in [.5,.7,.9,1.1]:
            p=pair_predictions(z,devinv,M,temperature,True,device,512);r={'epoch':epoch,'mode':'identity','temperature':temperature,'ordered':True,'development_rmse':float(np.mean((p-truth)**2)**.5)};history.append(r)
            if r['development_rmse']<best['development_rmse']:
                best=r.copy();torch.save({'state':current.state_dict(),'selection':best,'kind':family,'size':size},OUT/'diverse_best.pt')
        (OUT/'development_history.json').write_text(json.dumps(history,indent=2));print('DINO_RETRY_SELECTION',worker,json.dumps(best),flush=True)
    for epoch in range(epochs):
        # First four epochs adapt the new head to provided identities. Remaining
        # epochs include weakly weighted, automatically inferred identities.
        ids=known.copy() if epoch<3 else all_ids.copy();rng.shuffle(ids);model.train();correct=total=0
        lr=.001*(.08+.92*(1+math.cos(math.pi*epoch/epochs))/2)*min(1.,(epoch+1)/2)
        for group in opt.param_groups:group['lr']=lr*group['multiplier']
        for start_index in range(0,len(ids),batch):
            ix=torch.as_tensor(ids[start_index:start_index+batch],device=device);x=images[ix].float().unsqueeze(1)/127.5-1
            strong=augment(x,rng);noise_limit=torch.where(weights[ix]<1.,.12,.025)[:,None,None,None];strong=(strong+torch.randn_like(strong)*noise_limit*torch.rand(len(ix),1,1,1,device=device)).clamp(-1,1);x=torch.where(torch.rand(len(ix),1,1,1,device=device)<.4,strong,x)
            opt.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.float16):
                z=model(x);loss=(soft_distill_loss(z,ix)*weights[ix]).mean()
            scaler.scale(loss).backward();scaler.unscale_(opt);norm=nn.utils.clip_grad_norm_(model.parameters(),5)
            if not torch.isfinite(norm) and scaler.get_scale()<1e-8:raise RuntimeError('Persistent nonfinite gradients; stopping this worker')
            scaler.step(opt);scaler.update()
            with torch.no_grad():
                torch._foreach_mul_(av,.995);torch._foreach_add_(av,cv,alpha=.005)
                for name in avg:
                    if not avg[name].is_floating_point():avg[name].copy_(cur[name])
            correct+=int((z.argmax(1)==Y[ix]).sum());total+=len(ix)
            if start_index%65536==0:print('DINO_RETRY_PROGRESS',worker,family,epoch,start_index,'seconds',time.time()-start,flush=True)
        print('DINO_RETRY_EPOCH',worker,epoch,'accuracy',correct/total,'seconds',time.time()-start,flush=True)
        if epoch%2==1 or epoch==epochs-1:evaluate(averaged,epoch)
        # Reserve export time within Kaggle's session allowance.
        if time.time()-start>8*3600:print('DINO_RETRY_TIME_BUDGET_EXPORT',worker,flush=True);break
    ck=torch.load(OUT/'diverse_best.pt',map_location=device,weights_only=False);model.load_state_dict(ck['state']);best=ck['selection']
    flat,inv=np.unique(pairs[rows],return_inverse=True);inv=inv.reshape(-1,2);z=infer(model,images,flat,device,batch=128,flip=True);np.savez(OUT/'unlabeled_validation_logits.npz',indices=flat,rows=rows,pair_local=inv,logits=z,y=train.result.values[rows]);p=pair_predictions(z,inv,M,best['temperature'],True,device,512)
    audit=float(np.mean((p[6000:]-train.result.values[rows[6000:]])**2)**.5);best.update(audit_rmse=audit,audit_score=100*(1-audit/4.382900214041612));(OUT/'end_to_end_validation.json').write_text(json.dumps({'selected':best},indent=2));print('DINO_RETRY_AUDIT',worker,json.dumps(best),flush=True)
    flat,inv=np.unique(test,return_inverse=True);inv=inv.reshape(-1,2);z=infer(model,images,flat,device,batch=128,flip=True);np.savez(OUT/'test_logits.npz',indices=flat,pair_local=inv,logits=z);sample=pd.read_csv(data/'sample_submission.csv');sample['result']=pair_predictions(z,inv,M,best['temperature'],True,device,512);sample.to_csv(OUT/'submission_round2.csv',index=False)
    flat=np.unique(pairs[unknown]);z=infer(model,images,flat,device,batch=128,flip=True);np.savez(OUT/'full_training_logits.npz',indices=flat,logits=z);np.save(OUT/'matchup_matrix.npy',M);print('DINO_RETRY_EXPORT_COMPLETE',worker,flush=True)



if __name__=='__main__':
    import subprocess,sys
    p=argparse.ArgumentParser();p.add_argument('--worker',type=int);args=p.parse_args()
    if args.worker is None:
        assert torch.cuda.device_count()>=2,'Two GPUs required'
        jobs=[subprocess.Popen([sys.executable,__file__,'--worker',str(i)]) for i in range(2)];codes=[job.wait() for job in jobs];assert codes==[0,0],codes
    else:
        torch.cuda.set_device(args.worker);soft_distill_setup(args.worker);round2_train(args.worker,epochs=12)
