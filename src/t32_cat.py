import sys; sys.path.insert(0,'.')
from t23_base import *
a,b,y=labeled(); sim=np.load(sys.argv[1])
lg=lambda m: np.log(np.clip(m,1e-3,1-1e-3)/(1-np.clip(m,1e-3,1-1e-3)))
m=(y>0.02)&(y<0.98)&(sim>0.02)&(sim<0.98); r=lg(y)-lg(sim)
At,De,Sa,Sd=[2*S[:,k]+40 for k in (1,2,3,4)]
def bestcat(x,z):
    # best own-type multiplier same for both cats; compare A/D ratios
    return (Sa[x]/Sd[z] > At[x]/De[z]).astype(int)
ca,cb=bestcat(a,b),bestcat(b,a)
for i in range(2):
    for j in range(2):
        s=m&(ca==i)&(cb==j); print('cat_a',i,'cat_b',j,'n',s.sum(),'mean r %.3f'%r[s].mean())
# attacker's ratio spa/atk vs residual
q=np.log(Sa/At)
for lo,hi in [(-9,-.4),(-.4,-.15),(-.15,0),(0,.15),(.15,.4),(.4,9)]:
    s=m&(q[a]>=lo)&(q[a]<hi); s2=m&(q[b]>=lo)&(q[b]<hi); print('log(SpA/Atk) [%g,%g) as a: %.3f n %d | as b: %.3f'%(lo,hi,r[s].mean(),s.sum(),r[s2].mean()))
# margin of category choice
mg=np.abs(np.log(Sa[a]/Sd[b])-np.log(At[a]/De[b]))
for lo,hi in [(0,.05),(.05,.1),(.1,.2),(.2,.4),(.4,9)]:
    s=m&(mg>=lo)&(mg<hi); print('cat margin a [%g,%g) r %.3f n %d'%(lo,hi,r[s].mean(),s.sum()))
