#!/bin/bash
# tmpl6 test re-fit (config a2) of all tmpl5 test starts, 2 procs x 2 threads, resumable (re-run to continue).
cd /home/user/Pokewars/src
for p in 0 1; do NT=2 python tmpl6_run.py test --cfg a2 --part $p --nparts 2 >> ../out/tmpl6/run_test_a2_$p.log 2>&1 & done; wait
echo chain done > ../out/tmpl6/chain_done.txt
