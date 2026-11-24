#!/bin/bash
# t19: Kaggle GPU widened dense p2 refit (src/t19_data.py -> kaggle/tgpu/ds/dense2_{held,test}.npz: images with tmpl12 or tmpl18d p1 < 0.995,
# candidates = union of tmpl12 / tmpl18d top-16 minus the pairs already in out/tgpu/t14_dense). Same dataset-version wait as out/t18/pipe_dense.sh.
# Output -> out/tgpu/t19_dense2/{held,test}_*.npz
cd /home/user/Pokewars
K=friedmanmaxcornell/pokewars-tgpu; DS=friedmanmaxcornell/pokewars-tgpu-inputs; D=out/t19/k; O=out/t19; mkdir -p $D
JOBS="dense2:held:p2:R16:N16:P3,dense2:test:p2:R16:N16:P3"
if [ ! -f $O/ds_pushed ]; then
  kaggle datasets version -p kaggle/tgpu/ds -m "t19 dense2" 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds_pushed
fi
ok=0
for i in $(seq 90); do
  f=$(kaggle datasets files $DS 2>&1 | grep -v -i token | grep -c dense2_test.npz); s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1)
  echo "$(date -u +%H:%M) dense2_test listed=$f status=$s"
  if [ "$f" -ge 1 ]; then case "$s" in *ready*) ok=1; break;; esac; fi; sleep 60; done
[ $ok -eq 1 ] || { echo DATASET_NOT_LIVE; exit 1; }
sleep 120
if [ ! -f $O/k_pushed ]; then
  bash kaggle/tgpu/build.sh "$JOBS"
  kaggle kernels push -p kaggle/tgpu --accelerator NvidiaTeslaT4 -t 36000 > $O/push.out 2>&1; rc=$?
  grep -v -i token $O/push.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k_pushed; sleep 1800
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 1200; done
ls $D/dense2_test_*.npz >/dev/null 2>&1 || kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
ls -la $D; grep -h "JOB\|coarse\|gpus\|OOM\|Error\|Traceback" $D/*.log 2>/dev/null | grep -v -i token | tail -20
cd src
for s in held test; do J=dense2_${s}_p2_R16_N16_P3
  [ -f ../$D/$J.npz ] && [ ! -f ../out/tgpu/t19_dense2/${s}_000.npz ] && python -I tgpu_eval.py import --job ../$D/$J.npz --name t19_dense2
done
echo PIPE_DONE
