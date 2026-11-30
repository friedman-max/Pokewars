#!/bin/bash
# t24: Kaggle GPU training + scoring of the verification net (kaggle/vnet24; dataset friedmanmaxcornell/pokewars-t24-vnet = kaggle/vnet24_ds
# from `python -I src/t24_vnet.py pack`, plus masks.npz / lab.npz from pokewars-tgpu-inputs).  bash out/t24/pipe_vnet.sh '<CFGS json>' <outdir>
cd /home/user/Pokewars
K=friedmanmaxcornell/pokewars-t24-verify; DS=friedmanmaxcornell/pokewars-t24-vnet; CFGS="$1"; D=${2:-out/t24/kv}; O=out/t24; mkdir -p $D
if [ ! -f $O/vds_pushed ]; then
  kaggle datasets create -p kaggle/vnet24_ds 2>&1 | grep -v -i token | tail -2
  date -u > $O/vds_pushed
fi
ok=0
for i in $(seq 120); do
  f=$(kaggle datasets files $DS 2>&1 | grep -v -i token | grep -c labrows.npz); s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1)
  echo "$(date -u +%H:%M) labrows listed=$f status=$s"
  if [ "$f" -ge 1 ]; then case "$s" in *ready*) ok=1; break;; esac; fi; sleep 60; done
[ $ok -eq 1 ] || { echo DATASET_NOT_LIVE; exit 1; }
sleep 60
bash kaggle/vnet24/build.sh "$CFGS"
kaggle kernels push -p kaggle/vnet24 --accelerator NvidiaTeslaT4 -t 14400 > $D/push.out 2>&1; rc=$?
grep -v -i token $D/push.out
if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $D/push.out; then echo PUSH_FAILED; exit 1; fi
sleep 600
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 600; done
kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
ls -la $D; grep -h "ep \|scored\|DONE\|Error\|Traceback" $D/*.log 2>/dev/null | grep -v -i token | cut -c1-300 | tail -60
echo PIPE_DONE
