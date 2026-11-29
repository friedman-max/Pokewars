import numpy as np, glob, sys
L=lambda f: np.load(f).astype(np.float64)
fs=sorted(glob.glob('/home/user/Pokewars/out/t22/cpu/nh_hs_s*_M.npy')); print(len(fs),'seeds')
hs=np.mean([L(f) for f in fs],0); mix=L('/home/user/Pokewars/out/t21/nh_mix_M.npy')
np.save('/home/user/Pokewars/out/t22/nh_hs_M.npy',hs.astype(np.float32))
for w in (0.2,0.35):
    np.save(f'/home/user/Pokewars/out/t22/nh_hsmix{int(w*100)}_M.npy',((1-w)*hs+w*mix).astype(np.float32))
