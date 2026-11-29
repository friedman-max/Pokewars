cd /home/user/Pokewars/src
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1 --hid ../out/t22/hidden5_full.npy --simf 1"
mkdir -p ../out/t22/cpu
(for s in 1 2 3 4; do python hyb4.py $C --seed $s --pseudo ../out/pseudo_cc_noheld.npz --out ../out/t22/cpu/nh_hs_s$s > ../out/t22/cpu/nh_hs_s$s.log 2>&1; done) &
(for s in 1 2 3 4; do python hyb4.py $C --seed $s --pseudo ../out/pseudo_cc.npz --keep_held 1 --out ../out/t22/cpu/all_hs_s$s > ../out/t22/cpu/all_hs_s$s.log 2>&1; done) &
wait; echo CPU_DONE
