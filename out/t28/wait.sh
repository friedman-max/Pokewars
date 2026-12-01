#!/bin/bash
# t28: wait for the already-pushed kernel and download its outputs to $1 (after a container restart killed pipe.sh).
cd /home/user/Pokewars; K=friedmanmaxcornell/pokewars-t28-specialist; D=${1:-out/t28/k}; mkdir -p $D
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 300; done
date -u > $D/done_at
kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3
grep -h "DONE\|trained\|Error\|Traceback" $D/*.log 2>/dev/null | grep -v -i token | cut -c1-300 | tail -20
echo PIPE_DONE
