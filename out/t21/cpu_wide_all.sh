cd /home/user/Pokewars/src
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --full 1 --D 128 --H 512 --drop 0.1"
(for s in 1 3 5; do python hyb3.py $C --seed $s --pseudo ../out/pseudo_cc.npz --keep_held 1 --out ../out/t21/cpu/all_w1_s$s > ../out/t21/cpu/all_w1_s$s.log 2>&1; done) &
(for s in 2 4 6; do python hyb3.py $C --seed $s --pseudo ../out/pseudo_cc.npz --keep_held 1 --out ../out/t21/cpu/all_w1_s$s > ../out/t21/cpu/all_w1_s$s.log 2>&1; done) &
wait; echo CPU_DONE
