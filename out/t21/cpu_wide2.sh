cd /home/user/Pokewars/src
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1"
nh(){ python hyb3.py $C --seed $1 --pseudo ../out/pseudo_cc_noheld.npz --out ../out/t21/cpu/nh_w1_s$1 > ../out/t21/cpu/nh_w1_s$1.log 2>&1; }
al(){ python hyb3.py $C --seed $1 --pseudo ../out/pseudo_cc.npz --keep_held 1 --out ../out/t21/cpu/all_w1_s$1 > ../out/t21/cpu/all_w1_s$1.log 2>&1; }
(nh 7; nh 8; al 7; al 8) &
(nh 9; nh 10; al 9; al 10) &
wait; echo CPU_DONE
