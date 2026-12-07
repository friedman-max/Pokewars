import sys; sys.path.insert(0,'.')
from t23_base import *
M=np.load('../out/t25/all_h10_M.npy').astype(np.float64)/10; Sm=np.load(sys.argv[1]).astype(np.float64)/10
lg=lambda m: np.log(np.clip(m,1e-3,1-1e-3)/(1-np.clip(m,1e-3,1-1e-3)))
R=lg(M)-lg(Sm); R=(R-R.T)/2; np.fill_diagonal(R,0)
# only use informative cells (both not saturated)
W=((M>0.02)&(M<0.98)).astype(float); np.fill_diagonal(W,0)
c=(R*W).sum(1)/W.sum(1)
print('c sd', c.std(), 'pctl', np.percentile(c,[1,10,50,90,99]).round(2))
R2=R-(c[:,None]-c[None,:]); print('resid sd before/after (masked)', np.sqrt((R**2*W).sum()/W.sum()), np.sqrt((R2**2*W).sum()/W.sum()))
pk=pd.read_csv('../data/pokeapi/pokemon.csv').set_index('id'); sp=pd.read_csv('../data/pokeapi_moves/pokemon_species.csv').set_index('id')
spi=pk.loc[dex,'species_id'].values
F={'cls':np.arange(1025)*1.,'dex':dex*1.,'bst':S.sum(1),'hp':S[:,0],'atk':S[:,1],'def':S[:,2],'spa':S[:,3],'spd':S[:,4],'spe':S[:,5],'dual':(t2>0)*1.,'hid':HID*1.,
   'h':hw[:,0],'w':hw[:,1],'bexp':pk.loc[dex,'base_experience'].fillna(0).values*1.,'cap':sp.loc[spi,'capture_rate'].values*1.,'gen':sp.loc[spi,'generation_id'].values*1.,
   'leg':sp.loc[spi,'is_legendary'].values*1.,'growth':sp.loc[spi,'growth_rate_id'].values*1.,'happy':sp.loc[spi,'base_happiness'].fillna(0).values*1.}
for ty in range(1,19): F['ty%d'%ty]=((t1==ty)|(t2==ty))*1.
for n,f in F.items(): print(n, '%.3f'%np.corrcoef(f,c)[0,1], end=' | ')
print()
nm=pk.loc[dex,'identifier'].values; o=np.argsort(c)
print('low', [(nm[i],round(c[i],2)) for i in o[:15]]); print('high', [(nm[i],round(c[i],2)) for i in o[-15:]])
np.save('../out/t32/strres.npy',c)
h,e=np.histogram(c,bins=30); print(h, e.round(2))
