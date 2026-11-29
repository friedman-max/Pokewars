cd /home/user/Pokewars/src
PS=../out/pseudo_cc_noheld.npz
C="--threads 2 --ep 120 --lr 6e-3 --clip 1 --pseudo $PS --D 128 --H 512 --drop 0.1 --seed 1"
run(){ n=$1; shift; python hyb4.py $C "$@" --savev ../out/t22/v_$n > ../out/t22/v_$n.log 2>&1; }
(run hidsim --hid ../out/t22/hidden5.npy --simf 1) &
(run hid --hid ../out/t22/hidden5.npy) &
wait
echo SWEEP1_DONE
