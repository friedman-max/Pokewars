#!/bin/bash
# t22: tmpl22 = tmpl20 posteriors + matrix = mean of 5 hyb4 runs (wide D128 H512 drop0.1 + hidden 5-class cyclic factor
# --hid out/t22/hidden5_full.npy --simf 1). Held-clean twin out/t22/nh_hs_M.npy, production out/t22/all_hs_M.npy.
# Training (CPU, ~19 min/run, 2 lanes): python -I src/t22_hidden.py --full 1; bash out/t22/cpu_hs.sh (seeds 1-4); seed 5 from cpu_hs2.sh.
cd /home/user/Pokewars/out/t22
for s in 1 2 3 4 5; do [ -f cpu/nh_hs_s${s}_M.npy ] && [ -f cpu/all_hs_s${s}_M.npy ] || { echo "missing seed $s"; exit 1; }; done
cd ../../src
python -I -c "
import numpy as np
L=lambda f: np.load(f).astype(np.float64)
for k in ('nh','all'): np.save(f'../out/t22/{k}_hs_M.npy',np.mean([L(f'../out/t22/cpu/{k}_hs_s{s}_M.npy') for s in range(1,6)],0).astype(np.float32))"
python -I t21_build.py --M ../out/t22/all_hs_M.npy --Mh ../out/t22/nh_hs_M.npy --tag tmpl22
python -I t19_mat.py --tag tmpl20 --M ../out/t21/nh_mix_M.npy ../out/t22/nh_hs_M.npy
