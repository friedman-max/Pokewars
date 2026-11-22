#!/bin/bash
# t14: GPU precise look-alike refit (cfg p2 = antialiased renderer) of the confusable-set pairs (src/t14_data.py ->
# kaggle/tgpu/ds/prec_*.npz; coarse top-32 over ALL variants + exact/jittered starts from the a2gxd fits).
# Output: out/tgpu/t14_dense/<split>_<chunk>.npz (tgpu_eval import). Scoring: src/t14_score.py.
cd /home/user/Pokewars
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NT=2
K=friedmanmaxcornell/pokewars-tgpu; DS=friedmanmaxcornell/pokewars-tgpu-inputs; D=out/t14/k2; O=out/t14
JOBS="dense:test:p2:R16:N16:P3"
if [ ! -f $O/ds2_pushed ]; then
  kaggle datasets version -p kaggle/tgpu/ds -m "t14 dense_* top-K pairs" 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds2_pushed; sleep 120
fi
for i in $(seq 60); do s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) dataset $s"
  case "$s" in *ready*) break;; esac; sleep 60; done
if [ ! -f $O/k2_pushed ]; then
  bash kaggle/tgpu/build.sh "$JOBS"
  kaggle kernels push -p kaggle/tgpu --accelerator NvidiaTeslaT4 -t 21600 > $O/push2.out 2>&1; rc=$?
  grep -v -i token $O/push2.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push2.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k2_pushed; sleep 600
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 300; done
J=dense_test_p2_R16_N16_P3
[ -f $D/$J.npz ] || { mkdir -p $D && kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3; }
ls -la $D; grep -h "JOB\|coarse\|gpus\|OOM\|Error\|Traceback" $D/*.log 2>/dev/null | head -20
cd src
for s in test; do f=../$D/dense_${s}_p2_R16_N16_P3.npz
  [ -f $f ] && [ ! -f ../out/tgpu/t14_dense/${s}_000.npz ] && python -I tgpu_eval.py import --job $f --name t14_dense; done
echo PIPE_DONE
