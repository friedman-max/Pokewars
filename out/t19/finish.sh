#!/bin/bash
# t19 build (CPU after the Kaggle job): tmpl19 = hyb [tmpl18, + widened dense refit features (t14 dense + t19 dense2), m1]; tmpl19a = same with m2.
#  0. (GPU, done) python -I src/t19_data.py --p1 0.995 --K 16; bash out/t19/pipe_dense2.sh -> out/tgpu/t19_dense2/{held,test}_*.npz (3.68M fits, ~3.7 h on 2 x T4)
#  1. pose-prior best fit per (image, class) over t14_dense + t19_dense2              -> out/t19/prior_dense2_{held,test}.pkl
#  2. builds -> probs/tmpl19{,a}_{unl,test}_top32.npz, submissions/tgap_tmpl19{,a}.csv (row_ids checked against tmpl18d; tmpl18d replica checked)
# Needs the t18 inputs (out/t18/prior_*.pkl, out/t17/resid_*.pkl, ...): run out/t18/finish.sh first if missing.
cd /home/user/Pokewars/src
[ -f ../out/t19/prior_dense2_test.pkl ] || python -I t19_rerank.py prior
B='{"set":"base,pose,look,memb,resid:ex+mi+mb","K":24,"l2":0.003,"conf":0.75}'
L='{"set":"base,pose,look,memb,resid:ex+mi+mb,prior:1:lpp","K":24,"l2":0.003,"conf":0.75}'
TM18="{\"set\":\"base\",\"K\":24,\"hyb\":[$B,$L,2]}"
D2='{"set":"base,pose,look,memb,resid:ex+mi+mb,pdense2:dgpm+dim+dh+dmt","K":24,"l2":0.002,"conf":0.75}'
D3='{"set":"base,pose,look,memb,resid:ex+mi+mb,pdense2:dgpm+dim+dh+dmt","K":24,"l2":0.003,"conf":0.75}'
python -I t19_rerank.py build --tag tmpl19 --cfg "{\"set\":\"base\",\"K\":24,\"l2\":0.003,\"conf\":0.75,\"Ts\":[1.0],\"hyb\":[$TM18,$D2,1]}"
python -I t19_rerank.py build --tag tmpl19a --cfg "{\"set\":\"base\",\"K\":24,\"l2\":0.003,\"conf\":0.75,\"Ts\":[1.0],\"hyb\":[$TM18,$D3,2]}"
