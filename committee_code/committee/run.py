"""Production-only recovery. Never runs historical training mains or overwrites winners."""
import sys,json,time,hashlib,argparse,gc
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT/'best/source'),str(ROOT/'research/uncertainty_temperature')]
import numpy as np,pandas as pd,torch
from scipy.special import softmax
from threadpoolctl import threadpool_limits
import research_cpu_gate as gate
gate.ROOT=ROOT
MODELS=[('round5_focus/model1',.35),('round3_gpu/model0',.20),('dino_retry_gpu/model0',.15),('round2_vision_gpu/model0',.12),('dino_retry_gpu/model1',.10),('round4_tta_neutral/model0',.08)]
def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  while block:=f.read(8<<20):h.update(block)
 return h.hexdigest()
def save(path,value):path.write_text(json.dumps(value,indent=2))
def committee(kind,budget):
 filename='test_logits.npz' if kind=='TEST' else 'unlabeled_validation_logits.npz';hashes={};base=None;P=None
 for name,weight in MODELS:
  budget();path=ROOT/'artifacts'/name/filename;hashes[str(path.relative_to(ROOT))]=sha(path)
  with np.load(path) as z:
   if base is None:
    base={k:z[k] for k in ('indices','pair_local')};P=np.zeros((len(base['indices']),1025),dtype='float32')
    if kind!='TEST':base.update(rows=z['rows'],truth=z['y'])
   else:
    assert np.array_equal(z['indices'],base['indices']) and np.array_equal(z['pair_local'],base['pair_local'])
    if kind!='TEST':assert np.array_equal(z['rows'],base['rows']) and np.array_equal(z['y'],base['truth'])
   logits=z['logits'];assert logits.shape==P.shape and np.isfinite(logits).all()
   for lo in range(0,len(P),16384):
    budget();P[lo:lo+16384]+=softmax(logits[lo:lo+16384].astype('float32')/.8,axis=1)*weight
  del logits;gc.collect();print('Recovered',kind,name,flush=True)
 P/=P.sum(1,keepdims=True);np.save(OUT/(kind+'_committee.npy'),P);logits=np.log(P.clip(1e-30));np.save(OUT/(kind+'_committee_logprobs.npy'),logits);np.savez(OUT/(kind+'_index.npz'),**base);return P,logits,base,hashes

def posterior(logits,pairs,matrix,mask,budget):
 M=torch.tensor(matrix,dtype=torch.float32);G=torch.tensor(mask,dtype=torch.float32);A=M*G;parts=[]
 with torch.no_grad():
  for lo in range(0,len(pairs),1024):
   budget();ij=pairs[lo:lo+1024];a=torch.softmax(torch.tensor(logits[ij[:,0]].astype('float32'))/.8,1);b=torch.softmax(torch.tensor(logits[ij[:,1]].astype('float32'))/.8,1);a=(1-.0001)*a+.0001/1025;b=(1-.0001)*b+.0001/1025;den=((a@G)*b).sum(1);num=((a@A)*b).sum(1);parts.append(torch.where(den>1e-10,num/den.clamp_min(1e-20),torch.full_like(den,5.)).clamp(0,10).numpy())
 return np.concatenate(parts)

def main(mode):
 start=time.monotonic();cpu=time.process_time();threadpool_limits(2);torch.set_num_threads(2)
 def budget():assert time.monotonic()-start<600 and time.process_time()-cpu<1200,'Finite production recovery budget'
 with gate.exclusive_cpu_research('production_recovery_'+mode,timeout=30):
  protected=['submission_pokenet_v7_ultra.csv','submission_round580_best_leaderboard.csv','best/registry.json'];before={n:sha(ROOT/n) for n in protected};matrix=np.load(ROOT/'artifacts/round600_ultra_convex_completion/research_ultra_matchup_matrix.npy').astype('float32');mask=np.load(ROOT/'artifacts/novelty_round3/pair_allowed_mask.npy').astype('float32');assert matrix.shape==mask.shape==(1025,1025)
  if mode=='baseline':
   P,L,idx,hashes=committee('TEST',budget);assert len(P)==160000 and np.array_equal(idx['indices'][idx['pair_local']],np.load(ROOT/'cache/test_indices.npy'));base=pd.read_csv(ROOT/'submission_round580_best_leaderboard.csv');original=pd.read_csv(ROOT/'submission_pokenet_v7_ultra.csv');sample=pd.read_csv(ROOT/'competition_data/sample_submission.csv');assert len(base)==len(original)==len(sample)==80000 and np.array_equal(base['row_id'],sample['row_id']) and np.array_equal(original['row_id'],sample['row_id']);direct=posterior(L,idx['pair_local'],matrix,mask,budget);conf=P[idx['pair_local'][:,0]].max(1)*P[idx['pair_local'][:,1]].max(1);old=base['result'].to_numpy();dis=abs(direct-old);weights=np.clip(.40*(conf**1.5)*np.exp(-((dis/1.5)**2)),.05,.70);pred=((1-weights)*old+weights*direct).clip(0,10);error=abs(pred-original['result'].to_numpy());np.savez(OUT/'baseline_components.npz',row_id=sample['row_id'].to_numpy(),base580=old,direct=direct,joint_confidence=conf,weights=weights,prediction=pred);pd.DataFrame(dict(row_id=sample['row_id'],result=pred)).to_csv(OUT/'reproduced_baseline.csv',index=False,float_format='%.17g');r=dict(success=bool(error.max()<=1e-6),maximum_official_CSV_error=float(error.max()),RMSE_official_CSV_error=float(np.sqrt(np.mean(error**2))),rows=80000,original_sha256=before['submission_pokenet_v7_ultra.csv'],sources=hashes,source_matrix_sha256=sha(ROOT/'artifacts/round600_ultra_convex_completion/research_ultra_matchup_matrix.npy'),mask_sha256=sha(ROOT/'artifacts/novelty_round3/pair_allowed_mask.npy'),double_temperature_preserved=True,official_score=75.98671,seconds=time.monotonic()-start,originals_unchanged=True,official_submission=False,sealed_audit_opened=False);save(OUT/'baseline_report.json',r);print(json.dumps(r),flush=True)
  elif mode=='held':
   P,L,idx,hashes=committee('held',budget);expected=np.load(ROOT/'best/battle/research_index.npz');assert np.array_equal(idx['rows'],expected['rows']) and np.array_equal(idx['indices'],expected['indices']);from run import metrics
   values={}
   for label,path in [('M600','artifacts/round600_ultra_convex_completion/research_ultra_matchup_matrix.npy'),('M576','artifacts/round577_verify_count_pseudo_transfer/research_neural_matrix.npy')]:values[label]=posterior(L,idx['pair_local'],np.load(ROOT/path).astype('float32'),mask,budget)
   np.savez(OUT/'held_direct_predictions.npz',truth=idx['truth'],**values);report=dict(scope='Matched production committee direct component only; full580base heldpredictions not yet located',full_production_held_metrics_available=False,held_partitions={split:{k:metrics(v[sl],idx['truth'][sl],values['M600'][sl]) for k,v in values.items()} for split,sl in [('DEV',slice(0,6000)),('audit',slice(6000,None))]},sources=hashes,legacy_DEV_audit_shared_images=1224,extensive_validation_reuse=True,matrix_held_row_ancestry_unavailable=True,seconds=time.monotonic()-start,sealed_audit_opened=False);save(OUT/'held_direct_report.json',report);print(json.dumps(report),flush=True)
  elif mode=='A':
   assert json.loads((OUT/'baseline_report.json').read_text())['success'] and json.loads((OUT/'baseline_independent_verification.json').read_text())['success'];idx=np.load(OUT/'TEST_index.npz');L=np.load(OUT/'TEST_committee_logprobs.npy',mmap_mode='r');base=np.load(OUT/'baseline_components.npz',allow_pickle=True);direct=posterior(L,idx['pair_local'],np.load(ROOT/'artifacts/round577_verify_count_pseudo_transfer/research_neural_matrix.npy').astype('float32'),mask,budget);pred=((1-base['weights'])*base['base580']+base['weights']*direct).clip(0,10);np.savez(OUT/'A_components.npz',direct=direct,prediction=pred);frame=pd.read_csv(ROOT/'submission_pokenet_v7_ultra.csv');frame['result']=pred;frame.to_csv(OUT/'candidate_A_matrix576.csv',index=False,float_format='%.17g');delta=pred-base['prediction'];r=dict(mechanism='Onlydirectmatrix600to576;baselinevision,mask,epsilon,temperature,580baseandblendweightsfrozen',rows=len(pred),changed_rows=int((delta!=0).sum()),prediction_RMSE_change=float(np.sqrt(np.mean(delta**2))),maximum_prediction_change=float(abs(delta).max()),candidate_file='research/production_recovery/candidate_A_matrix576.csv',candidate_sha256=sha(OUT/'candidate_A_matrix576.csv'),seconds=time.monotonic()-start,official_submission=False,sealed_audit_opened=False);save(OUT/'A_report.json',r);print(json.dumps(r),flush=True)
  assert all(sha(ROOT/n)==h for n,h in before.items());budget()
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['baseline','held','A']);main(parser.parse_args().mode)
