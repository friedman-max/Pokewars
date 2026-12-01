#!/bin/bash
# t25: tmpl25 = tmpl20 posteriors + matrix = mean of 10 hyb5 runs (t23 config, seeds 1-5 from out/t23/cpu, seeds 6-10 from out/t25/cpu).
# Held-clean twin out/t25/nh_h10_M.npy, production out/t25/all_h10_M.npy.
# Training (CPU, ~20-50 min/run): bash out/t25/cpu_h5more.sh nh 6 7 8 9 10; bash out/t25/cpu_h5more.sh all 6 7 8 9 10 (t23 seeds: bash out/t23/cpu_h5.sh ...)
cd /home/user/Pokewars/out/t25
for s in 1 2 3 4 5; do [ -f ../t23/cpu/nh_h5_s${s}_M.npy ] && [ -f ../t23/cpu/all_h5_s${s}_M.npy ] || { echo "missing t23 seed $s"; exit 1; }; done
for s in 6 7 8 9 10; do [ -f cpu/nh_h5_s${s}_M.npy ] && [ -f cpu/all_h5_s${s}_M.npy ] || { echo "missing seed $s"; exit 1; }; done
cd ../../src
python -I -c "
import numpy as np
L=lambda f: np.load(f).astype(np.float64)
for k in ('nh','all'):
    fs=[f'../out/t23/cpu/{k}_h5_s{s}_M.npy' for s in range(1,6)]+[f'../out/t25/cpu/{k}_h5_s{s}_M.npy' for s in range(6,11)]
    np.save(f'../out/t25/{k}_h10_M.npy',np.mean([L(f) for f in fs],0).astype(np.float32))"
python -I t21_build.py --M ../out/t25/all_h10_M.npy --Mh ../out/t25/nh_h10_M.npy --tag tmpl25
python -I -c "
import pandas as pd, numpy as np
a=pd.read_csv('../submissions/tgap_tmpl25.csv'); b=pd.read_csv('../submissions/tgap_tmpl23.csv')
assert (a.iloc[:,0].values==b.iloc[:,0].values).all() and len(a)==80000
d=a.result.values-b.result.values; print('tmpl25 vs tmpl23 rms diff %.4f max %.3f'%(np.sqrt((d**2).mean()),np.abs(d).max()))"
python -I t19_mat.py --tag tmpl20 --M ../out/t23/nh_h5_M.npy ../out/t25/nh_h10_M.npy
