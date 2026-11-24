#!/bin/bash
# t19: hyb2 matrices on pseudo_cc with the held images' labels from BP with the tmpl18d prior (out/t19/ps/cc18d_*.npz),
# same recipe as out/mat2/fin.sh / out/t13/mat_seeds.sh. nh = held-clean twin (keep_held 0), all = test side (keep_held 1). Resumable.
cd /home/user/Pokewars/src
one() { k=$1; s=$2; o=../out/t19/m_${k}$s; [ -f ${o}_M.npy ] && return
  if [ $k = nh ]; then ps="--pseudo ../out/t19/ps/cc18d_noheld.npz"; else ps="--pseudo ../out/t19/ps/cc18d_full.npz --keep_held 1"; fi
  python hyb2.py --threads 2 --full 1 --ep 120 --lr 6e-3 --clip 1 --seed $s $ps --out $o > $o.log 2>&1; }
for s in 1 2 3 4 5 6; do one nh $s & one all $s; wait; done
python -c "import numpy as np; [np.save(f'../out/t19/{k}_ens_M.npy', np.mean([np.load(f'../out/t19/m_{k}{s}_M.npy') for s in range(1,7)],0)) for k in ('nh','all')]"
echo MAT_DONE
