"""Independent production probability, conditional expectation and blend replay."""
import sys,time,json,hashlib,csv,gc,argparse
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'best/source'))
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
def main(mode):
 start=time.monotonic();cpu=time.process_time();torch.set_num_threads(2);threadpool_limits(2)
 def budget():assert time.monotonic()-start<600 and time.process_time()-cpu<1200
 with gate.exclusive_cpu_research('production_recovery_independent_'+mode,timeout=30):
  r=json.loads((OUT/'baseline_report.json').read_text());assert r['success'];idx=np.load(OUT/'TEST_index.npz');globalpairs=np.load(ROOT/'cache/test_indices.npy');positions=np.searchsorted(idx['indices'],globalpairs);assert np.array_equal(idx['indices'][positions],globalpairs) and np.array_equal(positions,idx['pair_local']);source_matrix='artifacts/round600_ultra_convex_completion/research_ultra_matchup_matrix.npy' if mode=='baseline' else 'artifacts/round577_verify_count_pseudo_transfer/research_neural_matrix.npy';M=np.load(ROOT/source_matrix).astype('float64');known=pd.read_csv(ROOT/'competition_data/train.csv',usecols=['pokemon_id1','pokemon_id2']).dropna().to_numpy(dtype='int64')-1;G=np.triu(np.ones((1025,1025)),1);G[known[:,0],known[:,1]]=0;stored_mask=np.load(ROOT/'artifacts/novelty_round3/pair_allowed_mask.npy');assert sha(ROOT/'artifacts/novelty_round3/pair_allowed_mask.npy')==r['mask_sha256'];assert set(np.unique(stored_mask))=={0.,1.} and not np.any(stored_mask>G);extra_exclusions=int((G-stored_mask).sum());assert extra_exclusions==27254;G=stored_mask.astype('float64');P=np.zeros((160000,1025),dtype='float32') if mode=='baseline' else np.load(OUT/'TEST_committee.npy',mmap_mode='r');probability_error=None
  if mode=='baseline':
   for name,weight in MODELS:
    budget();path=ROOT/'artifacts'/name/'test_logits.npz';assert sha(path)==r['sources'][str(path.relative_to(ROOT))]
    with np.load(path) as z:
     assert np.array_equal(z['indices'],idx['indices']);logits=z['logits']
     for lo in range(0,len(P),16384):P[lo:lo+16384]+=torch.softmax(torch.tensor(logits[lo:lo+16384].astype('float32'))/.8,1).numpy()*weight
    del logits;gc.collect()
   P/=P.sum(1,keepdims=True);stored=np.load(OUT/'TEST_committee.npy',mmap_mode='r');probability_error=float(abs(P-stored).max());assert probability_error<1e-6
  parts=[];A=M*G
  for lo in range(0,len(positions),256):
   budget();ij=positions[lo:lo+256];a=np.maximum(P[ij[:,0]].astype('float64'),1e-30)**1.25;b=np.maximum(P[ij[:,1]].astype('float64'),1e-30)**1.25;a/=a.sum(1,keepdims=True);b/=b.sum(1,keepdims=True);a=.9999*a+.0001/1025;b=.9999*b+.0001/1025;den=np.einsum('ij,ij->i',a@G,b);num=np.einsum('ij,ij->i',a@A,b);parts.append(np.where(den>1e-10,num/den.clip(1e-20),5.).clip(0,10))
  direct=np.concatenate(parts);base=np.load(OUT/'baseline_components.npz',allow_pickle=True)
  if mode=='baseline':
   conf=P[positions[:,0]].max(1).astype('float64')*P[positions[:,1]].max(1).astype('float64');weight=np.maximum(.05,np.minimum(.70,.40*np.power(conf,1.5)*np.exp(-np.square((direct-base['base580'])/1.5))));pred=((1-weight)*base['base580']+weight*direct).clip(0,10);de=float(abs(direct-base['direct']).max());we=float(abs(weight-base['weights']).max());fe=float(abs(pred-base['prediction']).max());official=pd.read_csv(ROOT/'submission_pokenet_v7_ultra.csv')['result'].to_numpy();oe=float(abs(pred-official).max());assert max(de,we,fe,oe)<.0003;result=dict(success=True,all160000source_probabilities_max_error=probability_error,all80000direct_max_error=de,all80000gate_max_error=we,all80000final_max_error=fe,all80000officialCSV_max_error=oe,known_pair_exclusions_independently_checked=True,legacy_inferred_pair_exclusions=extra_exclusions,legacy_pseudo_label_ancestry_available=False,stored_mask_hash_verified=True,six_source_hashes_verified=True,rows=80000,seconds=time.monotonic()-start,official_submission=False,sealed_audit_opened=False);filename='baseline_independent_verification.json'
  else:
   saved=np.load(OUT/'A_components.npz');pred=((1-base['weights'])*base['base580']+base['weights']*direct).clip(0,10);de=float(abs(direct-saved['direct']).max());fe=float(abs(pred-saved['prediction']).max());assert max(de,fe)<.0003;candidate=OUT/'candidate_A_matrix576.csv'
   with candidate.open(newline='') as f:rows=list(csv.DictReader(f))
   assert len(rows)==80000 and all(x['row_id']==f'test-{i:06d}' for i,x in enumerate(rows));values=np.array([float(x['result']) for x in rows]);assert np.isfinite(values).all() and values.min()>=0 and values.max()<=10 and abs(values-saved['prediction']).max()<1e-12;ar=json.loads((OUT/'A_report.json').read_text());assert sha(candidate)==ar['candidate_sha256'];result=dict(success=True,all80000direct_max_error=de,all80000candidate_max_error=fe,independent_CSV_parse_and_prediction_arithmetic=True,only_matrix_changed=True,candidate_sha256=ar['candidate_sha256'],rows=80000,seconds=time.monotonic()-start,official_submission=False,sealed_audit_opened=False);filename='A_independent_verification.json'
  budget();(OUT/filename).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['baseline','A']);main(parser.parse_args().mode)
