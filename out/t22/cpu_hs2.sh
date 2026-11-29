cd /home/user/Pokewars/src
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1 --hid ../out/t22/hidden5_full.npy"
(for r in "hid 11 0" "hs 5 1" "hid 12 0"; do set -- $r; python hyb4.py $C --simf $3 --seed $2 --pseudo ../out/pseudo_cc_noheld.npz --out ../out/t22/cpu/nh_$1_s$2 > ../out/t22/cpu/nh_$1_s$2.log 2>&1; done) &
(for r in "hid 11 0" "hs 5 1" "hid 12 0"; do set -- $r; python hyb4.py $C --simf $3 --seed $2 --pseudo ../out/pseudo_cc.npz --keep_held 1 --out ../out/t22/cpu/all_$1_s$2 > ../out/t22/cpu/all_$1_s$2.log 2>&1; done) &
wait; echo CPU_DONE
