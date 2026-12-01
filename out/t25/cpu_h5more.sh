#!/bin/bash
# t25: more hyb5 seeds (exact t23 cpu_h5.sh config, pseudo_cc). usage: bash out/t25/cpu_h5more.sh nh|all seeds...
cd /home/user/Pokewars/src
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1 --hid ../out/t22/hidden5_full.npy --simf 1 --simM ../out/t23/tf_nsF_M.npy"
k=$1; shift
if [ $k = nh ]; then PS="--pseudo ../out/pseudo_cc_noheld.npz"; else PS="--pseudo ../out/pseudo_cc.npz --keep_held 1"; fi
for s in "$@"; do python hyb5.py $C --seed $s $PS --out ../out/t25/cpu/${k}_h5_s$s > ../out/t25/cpu/${k}_h5_s$s.log 2>&1; done
echo DONE $k "$@"
