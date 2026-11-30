#!/bin/bash
# t23: tmpl23 = tmpl20 posteriors + matrix = mean of 5 hyb5 runs (t22 hs config: wide D128 H512 drop0.1, --hid hidden5_full --simf 1,
# + structural generator-sim feature --simM out/t23/tf_nsF_M.npy). Held-clean twin out/t23/nh_h5_M.npy, production out/t23/all_h5_M.npy.
# Sim matrix: python -I src/t23_torch.py --val 0 --steps 500 --fsm 20 --ptype 1 --init out/t23/tf_ns.pt --out out/t23/tf_nsF --matout out/t23/tf_nsF_M.npy
# Training (CPU, ~20 min/run, 2 lanes): bash out/t23/cpu_h5.sh 1 2 3; bash out/t23/cpu_h5.sh 4 5
cd /home/user/Pokewars/out/t23
for s in 1 2 3 4 5; do [ -f cpu/nh_h5_s${s}_M.npy ] && [ -f cpu/all_h5_s${s}_M.npy ] || { echo "missing seed $s"; exit 1; }; done
cd ../../src
python -I -c "
import numpy as np
L=lambda f: np.load(f).astype(np.float64)
for k in ('nh','all'): np.save(f'../out/t23/{k}_h5_M.npy',np.mean([L(f'../out/t23/cpu/{k}_h5_s{s}_M.npy') for s in range(1,6)],0).astype(np.float32))"
python -I t21_build.py --M ../out/t23/all_h5_M.npy --Mh ../out/t23/nh_h5_M.npy --tag tmpl23
python -I -c "
import pandas as pd, numpy as np
a=pd.read_csv('../submissions/tgap_tmpl23.csv'); b=pd.read_csv('../submissions/tgap_tmpl22.csv')
assert (a.iloc[:,0].values==b.iloc[:,0].values).all()
d=a.result.values-b.result.values; print('tmpl23 vs tmpl22 rms diff %.4f max %.3f'%(np.sqrt((d**2).mean()),np.abs(d).max()))"
python -I t19_mat.py --tag tmpl20 --M ../out/t22/nh_hs_M.npy ../out/t23/nh_h5_M.npy
