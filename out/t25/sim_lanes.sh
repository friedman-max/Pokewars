#!/bin/bash
# t25: per-species sim (tm2-like: pst 1e-6, pmv 1e-4, chart, fsm; dst/lpm reset) K=5 OOF fits. Lane arg: A or B.
cd /home/user/Pokewars/out/t25
SC="--threads 2 --steps 800 --fsm 20 --ptype 1 --pst 1e-6 --pmv 1e-4 --chart 1 --init ../t23/tm2.pt --skip dst,lpm"
T=../../src/t23_torch.py
fit(){ v=$1; k=$2; shift 2; python -I $T $SC --val $v --fold $k --out sv${v}_f$k "$@" > sv${v}_f$k.log 2>&1; }
if [ "$1" = A ]; then
  fit 1 0; fit 1 1; fit 1 2; fit 0 0; fit 0 1; fit 0 2
else
  while pgrep -f "out pt_1e-6" >/dev/null; do sleep 30; done
  python -I $T --threads 2 --steps 1 --lr 1e-12 --fsm 20 --ptype 1 --pst 1e-6 --pmv 1e-4 --chart 1 --val 1 --init pt_1e-6.pt --matout sv1_full_M.npy > sv1_full_M.log 2>&1
  fit 1 3; fit 1 4; fit 0 3; fit 0 4
  python -I $T $SC --val 0 --out sv0_full --matout sv0_full_M.npy > sv0_full.log 2>&1
fi
echo LANE_DONE $1
