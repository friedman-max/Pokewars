#!/bin/bash
# t24: Kaggle GPU template fits of labeled images (truth + 11 hard negatives) for the verification net.
# src/t24_data.py -> kaggle/tgpu/ds/{lab,vlab_lab}.npz; kernel job vlab:lab:a2:R16:N6:P4 (deep() search, a2 refine).
# Waits until the new dataset version lists vlab_lab.npz before pushing the kernel (t14 lesson). Output -> out/t24/k/ (own dir).
cd /home/user/Pokewars
K=friedmanmaxcornell/pokewars-tgpu; DS=friedmanmaxcornell/pokewars-tgpu-inputs; D=out/t24/k; O=out/t24; mkdir -p $D
JOBS="vlab:lab:a2:R16:N6:P4"
if [ ! -f $O/ds_pushed ]; then
  kaggle datasets version -p kaggle/tgpu/ds -m "t24 labeled verification fits" 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds_pushed
fi
ok=0
for i in $(seq 120); do
  f=$(kaggle datasets files $DS 2>&1 | grep -v -i token | grep -c vlab_lab.npz); s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1)
  echo "$(date -u +%H:%M) vlab_lab listed=$f status=$s"
  if [ "$f" -ge 1 ]; then case "$s" in *ready*) ok=1; break;; esac; fi; sleep 60; done
[ $ok -eq 1 ] || { echo DATASET_NOT_LIVE; exit 1; }
sleep 120
if [ ! -f $O/k_pushed ]; then
  bash kaggle/tgpu/build.sh "$JOBS"
  kaggle kernels push -p kaggle/tgpu --accelerator NvidiaTeslaT4 -t 21600 > $O/push.out 2>&1; rc=$?
  grep -v -i token $O/push.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k_pushed; sleep 1200
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 900; done
J=vlab_lab_a2_R16_N6_P4
[ -f $D/$J.npz ] || kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
ls -la $D; grep -h "JOB\|coarse\|gpus\|OOM\|Error\|Traceback" $D/*.log 2>/dev/null | grep -v -i token | tail -20
date -u > $O/k_done
echo PIPE_DONE
