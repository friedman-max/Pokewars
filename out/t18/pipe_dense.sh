#!/bin/bash
# t18: Kaggle GPU dense p2 refit of the test pooled top-8 (images with tmpl12 pooled p1 < 0.98; kaggle/tgpu/ds/dense_test.npz,
# same selection as the held dense refit out/tgpu/t14_dense/held_*). Verifies the new dataset version actually lists
# dense_test.npz before pushing the kernel (t14's attempt ran on a stale version). Output -> out/tgpu/t14_dense/test_*.npz.
cd /home/user/Pokewars
K=friedmanmaxcornell/pokewars-tgpu; DS=friedmanmaxcornell/pokewars-tgpu-inputs; D=out/t18/k; O=out/t18
JOBS="dense:test:p2:R16:N16:P3"; J=dense_test_p2_R16_N16_P3
if [ ! -f $O/ds_pushed ]; then
  kaggle datasets version -p kaggle/tgpu/ds -m "t18 dense_test" 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds_pushed
fi
ok=0
for i in $(seq 90); do
  f=$(kaggle datasets files $DS 2>&1 | grep -v -i token | grep -c dense_test.npz); s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1)
  echo "$(date -u +%H:%M) dense_test listed=$f status=$s"
  if [ "$f" -ge 1 ]; then case "$s" in *ready*) ok=1; break;; esac; fi; sleep 60; done
[ $ok -eq 1 ] || { echo DATASET_NOT_LIVE; exit 1; }
sleep 120
if [ ! -f $O/k_pushed ]; then
  bash kaggle/tgpu/build.sh "$JOBS"
  kaggle kernels push -p kaggle/tgpu --accelerator NvidiaTeslaT4 -t 21600 > $O/push.out 2>&1; rc=$?
  grep -v -i token $O/push.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k_pushed; sleep 600
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 600; done
[ -f $D/$J.npz ] || kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
ls -la $D; grep -h "JOB\|coarse\|gpus\|OOM\|Error\|Traceback\|rows" $D/*.log 2>/dev/null | grep -v -i token | tail -20
cd src
[ -f ../$D/$J.npz ] && [ ! -f ../out/tgpu/t14_dense/test_000.npz ] && python -I tgpu_eval.py import --job ../$D/$J.npz --name t14_dense
echo PIPE_DONE
