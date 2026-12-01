#!/bin/bash
# t30: re-run v3-style pseudo labels (src/pseudo3.py, loopy BP) with the labeled-only matrix out/t30/lab_h5_M.npy. Args: name mode sigma eps T
cd /home/user/Pokewars/src; export OMP_NUM_THREADS=2
n=$1; mode=$2; s=$3; e=$4; T=$5
python -I t30_run.py pseudo3.py --mode $mode --matrix ../out/t30/lab_h5_M.npy --lik mix --sigma $s --eps $e --T $T --out ../out/t30/ps/${n}_${mode}.npz > ../out/t30/ps/${n}_${mode}.log 2>&1
