#!/bin/bash
# t30: hyb5 (t23 h5 config) with inconsistent pseudo rows dropped (--pdrop out/t30/pdrop_THR.npy). Args: kind(nh|all) thr seeds...
cd /home/user/Pokewars/src; export OMP_NUM_THREADS=${TH:-2}
C="--threads ${TH:-2} --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1 --hid ../out/t22/hidden5_full.npy --simf 1 --simM ../out/t23/tf_nsF_M.npy"
k=$1; t=$2; shift 2
if [ $k = nh ]; then PS="--pseudo ../out/pseudo_cc_noheld.npz"; else PS="--pseudo ../out/pseudo_cc.npz --keep_held 1"; fi
for s in "$@"; do python -I hyb5.py $C --seed $s $PS --pdrop ../out/t30/pdrop_$t.npy --out ../out/t30/cpu/${k}_d${t}_s$s > ../out/t30/cpu/${k}_d${t}_s$s.log 2>&1 & done
wait; echo DROP_DONE $k $t "$@"
