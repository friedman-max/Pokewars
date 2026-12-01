#!/bin/bash
# t30: labeled-only hyb5 (no pseudo rows) = out-of-sample matrix for checking the pseudo-labeled unlabeled battles.
cd /home/user/Pokewars/src
export OMP_NUM_THREADS=2
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1 --hid ../out/t22/hidden5_full.npy --simf 1 --simM ../out/t23/tf_nsF_M.npy"
for s in "$@"; do python -I hyb5.py $C --seed $s --out ../out/t30/cpu/lab_h5_s$s > ../out/t30/cpu/lab_h5_s$s.log 2>&1 & done
wait; echo LAB_DONE "$@"
