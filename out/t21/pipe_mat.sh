#!/bin/bash
# t21: Kaggle GPU matrix jobs. usage: bash out/t21/pipe_mat.sh JOBS.json RUN   (RUN = r1, r2, ...)
# Creates/versions dataset pokewars-mat-inputs (kaggle/mat_ds) once (flag out/t21/ds_<RUN>), waits until it is live,
# pushes kernel pokewars-t21-mat with the inlined jobs, waits for completion, downloads to out/t21/k_<RUN>/.
cd /home/user/Pokewars
J=$1; R=$2; K=friedmanmaxcornell/pokewars-t21-mat; DS=friedmanmaxcornell/pokewars-mat-inputs; O=out/t21; D=$O/k_$R; mkdir -p $D
if [ ! -f $O/ds_$R ]; then
  if kaggle datasets files $DS 2>&1 | grep -q hyb3.py; then kaggle datasets version -p kaggle/mat_ds -m "t21 $R" 2>&1 | grep -v -i token | tail -2
  else kaggle datasets create -p kaggle/mat_ds 2>&1 | grep -v -i token | tail -2; fi
  date -u > $O/ds_$R; sleep 120
fi
ok=0
for i in $(seq 60); do
  f=$(kaggle datasets files $DS 2>&1 | grep -v -i token | grep -c type_efficacy.csv); s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1)
  echo "$(date -u +%H:%M) listed=$f status=$s"
  if [ "$f" -ge 1 ]; then case "$s" in *ready*) ok=1; break;; esac; fi; sleep 60; done
[ $ok -eq 1 ] || { echo DATASET_NOT_LIVE; exit 1; }
sleep 60
if [ ! -f $O/k_${R}_pushed ]; then
  python kaggle/mat21/build.py $J
  kaggle kernels push -p kaggle/mat21 --accelerator NvidiaTeslaT4 -t 20000 > $O/push_$R.out 2>&1; rc=$?
  grep -v -i token $O/push_$R.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push_$R.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k_${R}_pushed; sleep 900
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 600; done
kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
ls $D | wc -l; grep -h "ALL_DONE\|rc=" $D/*.log 2>/dev/null | tail -5
echo PIPE_DONE
