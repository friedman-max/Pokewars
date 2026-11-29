cd /home/user/Pokewars/src
PS=../out/pseudo_cc_noheld.npz
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --pseudo $PS"
run(){ n=$1; shift; python hyb3.py $C "$@" --savev ../out/t21/v_$n > ../out/t21/v_$n.log 2>&1; }
(run base2 --seed 2; run rank16 --seed 1 --rank 16; run mse --seed 1 --loss mse) &
(run wide --seed 1 --D 128 --H 512 --drop 0.1; run l3 --seed 1 --layers 3; run l2e3 --seed 1 --l2e 3e-3) &
wait
echo SWEEP1_DONE
