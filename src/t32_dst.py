import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
import torch
z = torch.load(os.path.join(ROOT, 'out/t23/tf_s.pt')); d = z['dst'].numpy()
pk = pd.read_csv(os.path.join(ROOT,'data/pokeapi/pokemon.csv')).set_index('id')
print(pk.columns.tolist())
names=['hp','atk','def','spa','spd','spe']
bst=S.sum(1)
feats={'B_'+n:S[:,i] for i,n in enumerate(names)}
feats['bst']=bst; feats['dex']=dex.astype(float); feats['h']=hw[:,0]; feats['w']=hw[:,1]
for c in ['base_experience','order']:
    if c in pk: feats[c]=pk.loc[dex,c].values.astype(float)
rk=np.argsort(np.argsort(-S,1),1)
for i,n in enumerate(names): feats['rank_'+n]=rk[:,i].astype(float)
feats['dual']=(t2>0).astype(float); feats['hid']=HID.astype(float)
for i,n in enumerate(names):
    print(n, 'sd %.2f'%d[:,i].std(), ' '.join('%s:%.2f'%(k,np.corrcoef(v,d[:,i])[0,1]) for k,v in feats.items() if np.std(v)>0 and abs(np.corrcoef(v,d[:,i])[0,1])>0.1))
print('corr among offsets'); print(np.corrcoef(d.T).round(2))
# by type
for ty in range(1,19):
    m=(t1==ty)|(t2==ty); print(ty, m.sum(), d[m].mean(0).round(1))
# by generation (dex ranges)
gens=[0,151,251,386,493,649,721,809,905,1025]
for i in range(9):
    m=(dex>gens[i])&(dex<=gens[i+1]); print('gen',i+1,m.sum(), d[m].mean(0).round(1))
