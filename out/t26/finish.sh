#!/bin/bash
# t26: tmpl26 = tmpl25 matrix (out/t25/all_h10_M.npy, held twin nh_h10_M.npy) + in-set (test-row) exclusion weight alpha_s 0.8 (was 1.0)
#      [+ dense3 posteriors if A is accepted: see STATUS t26; PTAG below].
# A (GPU, optional): python -I src/t26_data.py; bash out/t26/pipe_dense3.sh (kernel job dense3:{held,test}:p2:R16:N16:P3 -> out/tgpu/t26_dense3);
#                    cd src; python -I t26_rerank.py prior; python -I t26_rerank.py eval --tag tmpl26a   (log out/t26/eval_dense3.log)
# B grid: cd src; python -I t26_mf.py --grid ...   (logs out/t26/mf*.log)
PTAG=${PTAG:-tmpl20}
cd /home/user/Pokewars/src
[ -f ../out/t25/all_h10_M.npy ] && [ -f ../out/t25/nh_h10_M.npy ] || { echo "missing t25 matrices: bash out/t25/finish.sh"; exit 1; }
python -I t21_build.py --M ../out/t25/all_h10_M.npy --Mh ../out/t25/nh_h10_M.npy --tag tmpl26 --ptag $PTAG --alpha_s 0.8
python -I -c "
import pandas as pd, numpy as np
a=pd.read_csv('../submissions/tgap_tmpl26.csv'); b=pd.read_csv('../submissions/tgap_tmpl25.csv')
assert (a.iloc[:,0].values==b.iloc[:,0].values).all() and len(a)==80000
d=a.result.values-b.result.values; print('tmpl26 vs tmpl25 rms diff %.4f max %.3f'%(np.sqrt((d**2).mean()),np.abs(d).max()))"
