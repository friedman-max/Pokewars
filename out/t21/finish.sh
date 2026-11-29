#!/bin/bash
# t21: tmpl21 = tmpl20 posteriors + matrix mix 0.5 * [6-seed hyb2 (production ps3)] + 0.5 * [10-seed wide hyb3 (D128 H512 drop 0.1)].
# CPU only. Each wide run ~19 min (2 threads); 20 runs (10 held-clean nh + 10 production all), 2 in parallel -> ~3.3 h.
# Held-clean twin: out/t21/nh_mix_M.npy (old6 = fin_nh1-3 + t13 m_nh4-6, plus wide nh1-10); production: out/t21/all_mix_M.npy.
cd /home/user/Pokewars/out/t21
for s in 1 2 3 4 5 6 7 8 9 10; do [ -f cpu/nh_w1_s${s}_M.npy ] && [ -f cpu/all_w1_s${s}_M.npy ] || { echo "missing seed $s: run cpu_wide.sh, cpu_wide_all.sh, cpu_wide2.sh"; exit 1; }; done
# (training, already done: bash cpu_wide.sh; bash cpu_wide_all.sh; bash cpu_wide2.sh)
cd ../../src
python -c "
import numpy as np
L=lambda f: np.load(f).astype(np.float64)
o=np.mean([L(f) for f in ['../out/mat2/fin_nh%d_M.npy'%s for s in (1,2,3)]+['../out/t13/m_nh%d_M.npy'%s for s in (4,5,6)]],0)
wn=np.mean([L(f'../out/t21/cpu/nh_w1_s{s}_M.npy') for s in range(1,11)],0); wa=np.mean([L(f'../out/t21/cpu/all_w1_s{s}_M.npy') for s in range(1,11)],0)
np.save('../out/t21/nh_mix_M.npy',((o+wn)/2).astype(np.float32)); np.save('../out/t21/all_mix_M.npy',((L('../models/matrix_ens_ps3.npy')+wa)/2).astype(np.float32))"
python -I t21_build.py --M ../out/t21/all_mix_M.npy --Mh ../out/t21/nh_mix_M.npy --tag tmpl21
python -I t19_mat.py --tag tmpl20 --M ../out/t21/nh_mix_M.npy
