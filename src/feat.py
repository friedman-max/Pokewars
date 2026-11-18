import pandas as pd, numpy as np
import os
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..')
c2d=np.load(os.path.join(ROOT,'data','class_to_dex.npy'))
D=os.path.join(ROOT,'data','pokeapi')+os.sep
st=pd.read_csv(D+'pokemon_stats.csv').pivot(index='pokemon_id',columns='stat_id',values='base_stat')
ty=pd.read_csv(D+'pokemon_types.csv')
eff=pd.read_csv(D+'type_efficacy.csv')
pk=pd.read_csv(D+'pokemon.csv').set_index('id')
def species_table():
    dex=c2d if c2d.min()>=1 else c2d+1
    S=st.loc[dex].values.astype(float)  # 6 stats
    t1=np.zeros(len(dex),int); t2=np.zeros(len(dex),int)
    g=ty.groupby('pokemon_id')
    for i,d in enumerate(dex):
        r=g.get_group(d).sort_values('slot').type_id.values
        t1[i]=r[0]; t2[i]=r[1] if len(r)>1 else 0
    hw=pk.loc[dex,['height','weight']].values.astype(float)
    return dex,S,t1,t2,hw
E=np.ones((19,19))
for _,r in eff.iterrows(): E[r.damage_type_id,r.target_type_id]=r.damage_factor/100
E[:,0]=1
def mult(at,d1,d2): return E[at,d1]*E[at,d2]
