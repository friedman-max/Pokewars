#!/bin/bash
# t28: push dataset pokewars-t28-spec (kaggle/spec28_ds), wait until it lists spec.npz + gen_sub.npz, build + push kernel
# pokewars-t28-spec with CFGS=$1, wait, download outputs to $2.   bash out/t28/pipe.sh '<CFGS json>' out/t28/k
cd /home/user/Pokewars
K=friedmanmaxcornell/pokewars-t28-specialist; DS=friedmanmaxcornell/pokewars-t28-spec; CFGS="$1"; D=${2:-out/t28/k}; O=out/t28; mkdir -p $D
if [ ! -f $O/ds_pushed ]; then
  kaggle datasets create -p kaggle/spec28_ds 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds_pushed
fi
ok=0
for i in $(seq 120); do
  f=$(kaggle datasets files $DS 2>&1 | grep -v -i token | grep -c -E 'spec.npz|gen_sub.npz'); s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1)
  echo "$(date -u +%H:%M) files listed=$f status=$s"
  if [ "$f" -ge 2 ]; then case "$s" in *ready*) ok=1; break;; esac; fi; sleep 60; done
[ $ok -eq 1 ] || { echo DATASET_NOT_LIVE; exit 1; }
sleep 60
bash kaggle/spec28/build.sh "$CFGS"
kaggle kernels push -p kaggle/spec28 --accelerator NvidiaTeslaT4 -t 10800 > $D/push.out 2>&1; rc=$?
grep -v -i token $D/push.out
if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $D/push.out; then echo PUSH_FAILED; exit 1; fi
date -u > $D/pushed_at
sleep 600
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 300; done
date -u > $D/done_at
kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
ls -la $D; grep -h "DONE\|trained\|Error\|Traceback" $D/*.log 2>/dev/null | grep -v -i token | cut -c1-300 | tail -40
echo PIPE_DONE
