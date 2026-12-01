#!/bin/bash
# t30: tmpl30 = tmpl29 (tmpl20 posteriors via probs/tmpl29p_*, all_h10 matrix, alpha_s 0.8, unl floor -4) with the unlabeled-train
#      battles whose v3 pseudo pair is inconsistent with their own result (|result - labeled-only matrix out/t30/lab_h5_M.npy| > 0.5)
#      removed from the unl exclusion term. Held check + build (CPU ~1 min). Needs probs/tmpl29p_* (out/t29/finish.sh) and out/t30/lab_h5_M.npy
#      (mean of out/t30/cpu/lab_h5_s1,s2 from `bash out/t30/lab_only.sh 1 2`, ~17 min on 4 cores).
export OMP_NUM_THREADS=4
cd /home/user/Pokewars/src
python -I t30_build.py --ptag tmpl29p --tag tmpl30 --thr 0.5
