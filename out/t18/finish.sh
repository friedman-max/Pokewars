#!/bin/bash
# t18 build (CPU): tmpl18 = tmpl17 + calibrated-pose-prior feature (lpp) via an identity-only hybrid (top-2 of the lpp model).
#  1. labeled wide-box truth fits (4 per class, ~55 min on 4 cores)  -> out/t18/labfit_a2_{0..3}.npz
#  2. pose prior + prior-adjusted a2gxd scores                         -> out/t18/prior_{held,test}.pkl, prior_dense_held.pkl
#  3. re-ranker build                                                  -> probs/tmpl18_{unl,test}_top32.npz, submissions/tgap_tmpl18.csv
cd /home/user/Pokewars/src
if [ ! -f ../out/t18/labfit_a2_3.npz ]; then
  for p in 0 1 2 3; do python -I t18_labfit.py --per 4 --part $p --nparts 4 --nt 1 > ../out/t18/labfit_$p.log 2>&1 & done; wait
fi
python -I t18_posedist.py a2
[ -f ../out/t18/prior_test.pkl ] || python -I t18_prior.py
B='{"set":"base,pose,look,memb,resid:ex+mi+mb","K":24,"l2":0.003,"conf":0.75}'
L='{"set":"base,pose,look,memb,resid:ex+mi+mb,prior:1:lpp","K":24,"l2":0.003,"conf":0.75}'
python -I t18_rerank.py build --tag tmpl18 --cfg "{\"set\":\"base\",\"K\":24,\"l2\":0.003,\"conf\":0.75,\"Ts\":[1.0],\"hyb\":[$B,$L,2]}"
# optional tmpl18d = hyb [tmpl18, + t14 dense refit features with the pose prior (dgpm+dim+dh+dmt), m1]; needs the test dense refit
# (Kaggle, bash out/t18/pipe_dense.sh -> out/tgpu/t14_dense/test_*) and out/t18/prior_dense_{held,test}.pkl
if ls ../out/tgpu/t14_dense/test_000.npz >/dev/null 2>&1; then
  [ -f ../out/t18/prior_dense_test.pkl ] || python -I t18_prior.py dense
  D='{"set":"base,pose,look,memb,resid:ex+mi+mb,pdense:dgpm+dim+dh+dmt","K":24,"l2":0.003,"conf":0.75}'
  python -I t18_rerank.py build --tag tmpl18d --cfg "{\"set\":\"base\",\"K\":24,\"l2\":0.003,\"conf\":0.75,\"Ts\":[1.0],\"hyb\":[{\"set\":\"base\",\"K\":24,\"hyb\":[$B,$L,2]},$D,1]}"
fi
