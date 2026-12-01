#!/bin/bash
# t25: hyb5 production runs with v3 pseudo labels (out/pseudo3/v3_{noheld_}top.npz hard top-1, conf>0.99) instead of pseudo_cc.
# usage: bash out/t25/cpu_v3.sh nh|all seeds...
cd /home/user/Pokewars/src
C=$(cat ../out/t25/prodC.txt); k=$1; shift
if [ $k = nh ]; then PS="--pseudo ../out/pseudo3/v3_noheld_top.npz"; else PS="--pseudo ../out/pseudo3/v3_top.npz --keep_held 1"; fi
for s in "$@"; do python hyb6.py $C --seed $s $PS --out ../out/t25/cpu/${k}_v3_s$s > ../out/t25/cpu/${k}_v3_s$s.log 2>&1; done
echo DONE $k "$@"
