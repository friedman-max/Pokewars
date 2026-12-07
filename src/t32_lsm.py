import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
d=np.load(os.path.join(ROOT,'out/t32/sm1_lsm.npy'))
pk=pd.read_csv(os.path.join(ROOT,'data/pokeapi/pokemon.csv')).set_index('id')
sp=pd.read_csv(os.path.join(ROOT,'data/pokeapi_moves/pokemon_species.csv')).set_index('id')
nm=pk.loc[dex,'identifier'].values
ag=(d[:,1]+d[:,3])/2-d[:,0]
o=np.argsort(ag)
print('low aggr', [(nm[i], round(ag[i],2)) for i in o[:25]])
print('high aggr', [(nm[i], round(ag[i],2)) for i in o[-25:]])
spi=pk.loc[dex,'species_id'].values
F={c:sp.loc[spi,c].values.astype(float) for c in ['generation_id','capture_rate','base_happiness','is_baby','hatch_counter','growth_rate_id','is_legendary','is_mythical','gender_rate','color_id','shape_id']}
F['evolves']=sp.loc[spi,'evolves_from_species_id'].notna().values.astype(float)
F['bst']=S.sum(1); F['spe']=S[:,5]; F['dual']=(t2>0)*1.
for k,v in F.items():
    v=np.nan_to_num(v); print(k, ' '.join('%.2f'%np.corrcoef(v,x)[0,1] for x in [ag, d[:,1], d[:,0], d[:,2], d[:,4], d[:,5]]))
for ty in range(1,19):
    m=(t1==ty)|(t2==ty); print(ty, m.sum(), 'ag %.3f'%ag[m].mean(), d[m].mean(0).round(3))
