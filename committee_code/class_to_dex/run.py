"""Bind public alpha silhouettes to supplied classes without outcome labels."""
import sys,time,json,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'best/source'))
import numpy as np
import torch
from PIL import Image
from scipy.special import log_softmax,logsumexp
from scipy.linalg import solve_triangular
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from best_models import load_backbone,mean_flip_features
import research_cpu_gate as gate
gate.ROOT=ROOT

def project(raw,path):
    g=np.load(path);out=np.empty(raw.shape,dtype='float32')
    for lo in range(0,len(raw),2048):
        z=solve_triangular(g['cholesky'],((raw[lo:lo+2048].astype('float64')-g['mean'])/g['std']).T,lower=True).T.astype('float32');out[lo:lo+len(z)]=z/np.linalg.norm(z,axis=1,keepdims=True).clip(1e-12)
    return out

def assignment(cost):
    rows,cols=linear_sum_assignment(-cost);assert np.array_equal(rows,np.arange(1025)) and len(np.unique(cols))==1025
    inverse=np.empty(1025,dtype='int64');inverse[cols]=rows+1
    return cols,inverse

def main():
    threadpool_limits(2);torch.set_num_threads(2);start=time.monotonic();cpu=time.process_time()
    assert json.loads((ROOT/'research/artwork_mapping/download_manifest.json').read_text())['complete']
    with gate.exclusive_cpu_research('new_full_alpha_silhouette_binding',timeout=30):
        pixels=[]
        for dex in range(1,1026):
            im=Image.open(ROOT/'research/artwork_mapping/official_artwork'/f'{dex}.png').convert('RGBA')
            for crop in (False,True):
                v=im.crop(im.getbbox()) if crop else im.copy()
                if crop:
                    side=max(v.size);square=Image.new('RGBA',(side,side),(0,0,0,0));square.alpha_composite(v,((side-v.width)//2,(side-v.height)//2));v=square
                bg=Image.new('RGBA',v.size,'white');bg.alpha_composite(v);alpha=np.asarray(v.getchannel('A'),dtype='uint8');assert alpha.min()<alpha.max(),('Missing alpha silhouette',dex)
                pixels.append(np.asarray(Image.fromarray(255-alpha).resize((32,32),Image.Resampling.LANCZOS)))
        pixels=np.stack(pixels);np.save(OUT/'reference_pixels.npy',pixels);F={};L={}
        for name in ('tiny','dino'):
            model=load_backbone(name);values=[]
            for lo in range(0,len(pixels),64):
                assert time.monotonic()-start<600 and time.process_time()-cpu<1000,'Finite artwork inference budget'
                values.append(mean_flip_features(model,pixels[lo:lo+64]))
                if lo%512==0:print('artwork features',name,lo+len(values[-1]),'/',len(pixels),'seconds',round(time.monotonic()-start,1),flush=True)
            F[name]=np.concatenate(values);L[name]=log_softmax(F[name]@model.classifier.weight.detach().numpy().T+model.classifier.bias.detach().numpy(),axis=1)
            np.save(OUT/f'{name}_reference_features.npy',F[name]);np.save(OUT/f'{name}_reference_logprobs.npy',L[name]);del model;gc.collect()
        inference_seconds=time.monotonic()-start;density_start=time.monotonic()
        old=ROOT/'artifacts/round597_strong_register_feature_bank';extra=ROOT/'artifacts/round620_expanded_identity_features';s=np.load(old/'research_split.npz');e=np.load(extra/'research_split.npz');n0=int(s['train_count']);labels=np.r_[s['labels'][:n0],e['labels']];sort=np.argsort(labels,kind='stable');ids=np.r_[s['train_indices'],e['indices']][sort];assert np.array_equal(labels[sort],np.repeat(np.arange(1025),149))
        raw=np.concatenate([np.load(old/'research_features.npy',mmap_mode='r')[:n0],np.load(extra/'research_features.npy',mmap_mode='r')])[sort]
        dg=ROOT/'artifacts/round704_train_only_diagonal_metric/research_metric.npz';D=project(raw,dg);del raw;QD=project(F['dino'],dg)
        tiny=ROOT/'artifacts/round741_tiny_feature_owner/remote_output';ts=np.load(tiny/'research_split.npz');sorting=np.argsort(ts['indices']);pos=np.searchsorted(ts['indices'][sorting],ids);assert np.array_equal(ts['indices'][sorting][pos],ids);pos=sorting[pos];assert np.all(pos<int(ts['train_count']))
        tg=ROOT/'artifacts/round746_global_dual_feature_identity_retrieval/research_tiny_geometry.npz';T=project(np.array(np.load(tiny/'research_features.npy',mmap_mode='r')[pos]),tg);QT=project(F['tiny'],tg)
        density=np.empty((len(pixels),1025),dtype='float32')
        for lo in range(0,len(pixels),64):
            assert time.monotonic()-density_start<300,'Finite assignment-density budget'
            sim=(.25*(QD[lo:lo+64]@D.T)+.75*(QT[lo:lo+64]@T.T))/.015;ld=logsumexp(sim.reshape(-1,1025,149),axis=2);density[lo:lo+len(ld)]=ld-logsumexp(ld,axis=1,keepdims=True)
        def views(x):return x.reshape(1025,2,1025).mean(1)
        affinities=dict(dino=views(L['dino']),tiny=views(L['tiny']),retrieval=views(density),joint=views(.4*L['dino']+.4*L['tiny']+.2*np.maximum(density,np.log(1e-30))))
        results={name:assignment(a) for name,a in affinities.items()};col,mapping=results['joint'];joint=affinities['joint'];p=np.exp(joint-logsumexp(joint,axis=1,keepdims=True));other=joint.copy();other[np.arange(1025),col]=-np.inf;gap=joint[np.arange(1025),col]-other.max(1)
        records=[dict(dex=i+1,supplied_class=int(col[i]+1),selected_local_probability=float(p[i,col[i]]),margin=float(gap[i]),dino_class=int(results['dino'][0][i]+1),tiny_class=int(results['tiny'][0][i]+1),retrieval_class=int(results['retrieval'][0][i]+1)) for i in range(1025)]
        np.save(OUT/'class_to_dex.npy',mapping);np.savez(OUT/'assignment_evidence.npz',**affinities,**{name+'_class_to_dex':r[1] for name,r in results.items()})
        report=dict(complete=True,method='Predeclared one-to-one classifier/retrieval affinity; no outcome labels read',species=1025,training_anchors=len(ids),agreements={name:int(np.sum(r[0]==col)) for name,r in results.items() if name!='joint'},independent_backbones_agree=int(np.sum(results['dino'][0]==results['tiny'][0])),forced_away_from_local_max=int(np.sum(gap<0)),selected_probability_quantiles=np.quantile(p[np.arange(1025),col],[0,.1,.5,.9,1]).tolist(),records=records,lowest_margins=sorted(records,key=lambda r:r['margin'])[:100],inference_seconds=inference_seconds,density_seconds=time.monotonic()-density_start,total_seconds=time.monotonic()-start,validation_reuse='Legacy trained backbones and known-image geometry selection; agreement is not mapping accuracy.',battle_outcomes_read=False,sealed_audit_opened=False,competition_export=False,official_submission=False)
        (OUT/'mapping_report.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:report[k] for k in ['complete','agreements','independent_backbones_agree','forced_away_from_local_max','selected_probability_quantiles','inference_seconds','density_seconds']},indent=2),flush=True)

if __name__=='__main__':main()
