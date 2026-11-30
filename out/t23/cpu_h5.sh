#!/bin/bash
# t23: hyb5 production runs (= t22 hs config + structural generator-sim feature out/t23/tf_nsF_M.npy), seeds given as args.
cd /home/user/Pokewars/src
while [ ! -f ../out/t23/tf_nsF_M.npy ]; do sleep 30; done
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1 --hid ../out/t22/hidden5_full.npy --simf 1 --simM ../out/t23/tf_nsF_M.npy"
mkdir -p ../out/t23/cpu
SEEDS="$@"
(for s in $SEEDS; do python hyb5.py $C --seed $s --pseudo ../out/pseudo_cc_noheld.npz --out ../out/t23/cpu/nh_h5_s$s > ../out/t23/cpu/nh_h5_s$s.log 2>&1; done) &
(for s in $SEEDS; do python hyb5.py $C --seed $s --pseudo ../out/pseudo_cc.npz --keep_held 1 --out ../out/t23/cpu/all_h5_s$s > ../out/t23/cpu/all_h5_s$s.log 2>&1; done) &
wait; echo CPU_DONE $SEEDS
