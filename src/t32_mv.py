import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from t23_base import *
d=np.load(os.path.join(ROOT,'out/t32/sm1_lsm.npy')); ag=(d[:,1]+d[:,3])/2-d[:,0]
pm=pd.read_csv(os.path.join(ROOT,'data/pokeapi_moves/pokemon_moves.csv'))
mv=pd.read_csv(os.path.join(ROOT,'data/pokeapi_moves/moves.csv')).set_index('id')
pm=pm.join(mv[['type_id','power','accuracy','damage_class_id']],on='move_id')
dexs=set(dex.tolist())
pm=pm[pm.pokemon_id.isin(dexs)]
tt={d_:(t1[i],t2[i]) for i,d_ in enumerate(dex)}
pm['own']=[ty in tt[p] for p,ty in zip(pm.pokemon_id,pm.type_id)]
res={}
for nm,sub in [('lvl_all',pm[pm.pokemon_move_method_id==1]),('all',pm),('lvl_sv',pm[(pm.pokemon_move_method_id==1)&(pm.version_group_id==25)])]:
    g=sub.drop_duplicates(['pokemon_id','move_id'])
    dm=g[g.damage_class_id>1]
    f=pd.DataFrame(index=dex)
    f['n']=g.groupby('pokemon_id').size(); f['nstat']=g[g.damage_class_id==1].groupby('pokemon_id').size()
    f['fstat']=f.nstat/f.n
    o=dm[dm.own]; f['maxown']=o.groupby('pokemon_id').power.max(); f['meanown']=o.groupby('pokemon_id').power.mean()
    f['maxany']=dm.groupby('pokemon_id').power.max(); f['meanany']=dm.groupby('pokemon_id').power.mean()
    f['accown']=o.groupby('pokemon_id').accuracy.mean()
    f=f.loc[dex].fillna(f.median())
    for c in f.columns:
        v=f[c].values.astype(float); print(nm,c,' '.join('%.2f'%np.corrcoef(v,x)[0,1] for x in [ag,d[:,0],d[:,1],d[:,2],d[:,3],d[:,4],d[:,5]]))
