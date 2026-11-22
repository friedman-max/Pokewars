#!/bin/bash
# t14: GPU precise look-alike refit (cfg p2 = antialiased renderer) of the confusable-set pairs (src/t14_data.py ->
# kaggle/tgpu/ds/prec_*.npz; coarse top-32 over ALL variants + exact/jittered starts from the a2gxd fits).
# Output: out/tgpu/t14_prec/<split>_<chunk>.npz (tgpu_eval import). Scoring: src/t14_score.py.
cd /home/user/Pokewars
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NT=2
K=friedmanmaxcornell/pokewars-tgpu; DS=friedmanmaxcornell/pokewars-tgpu-inputs; D=out/t14/k; O=out/t14
JOBS="prec:held:p2:R32:N32:P3,prec:test:p2:R32:N32:P3"
if [ ! -f $O/ds_pushed ]; then
  kaggle datasets version -p kaggle/tgpu/ds -m "t14 prec_* look-alike pairs" 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds_pushed; sleep 120
fi
for i in $(seq 60); do s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) dataset $s"
  case "$s" in *ready*) break;; esac; sleep 60; done
if [ ! -f $O/k_pushed ]; then
  bash kaggle/tgpu/build.sh "$JOBS"
  kaggle kernels push -p kaggle/tgpu --accelerator NvidiaTeslaT4 -t 21600 > $O/push.out 2>&1; rc=$?
  grep -v -i token $O/push.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k_pushed; sleep 600
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 300; done
J=prec_test_p2_R32_N32_P3
[ -f $D/$J.npz ] || { mkdir -p $D && kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3; }
ls -la $D; grep -h "JOB\|coarse\|gpus\|OOM\|Error\|Traceback" $D/*.log 2>/dev/null | head -20
cd src
for s in held test; do f=../$D/prec_${s}_p2_R32_N32_P3.npz
  [ -f $f ] && [ ! -f ../out/tgpu/t14_prec/${s}_000.npz ] && python -I tgpu_eval.py import --job $f --name t14_prec; done
echo PIPE_DONE
