#!/bin/bash
# tmpl14 = tmpl12 template source + finizen/palafin-zero tie split (identical silhouettes; tgap2 --tie). No GPU needed.
cd /home/user/Pokewars/src
python -I t14_score.py build --tag tmpl14 --tie 1 2>&1 | tail -3 && \
python tmpl10_pool.py --tags tmpl14 --variants std --Ts 1.0 --save 2>&1 | tail -2 && \
python tgap2.py held --tags tmpl14 --as 1.0 --Ts 0.9,1.0,1.1 --hpseudo ../out/pseudo3/v3_noheld_top.npz --tie ../out/t14/tie_tmpl14.npz 2>&1 | grep "a_s\|tie" && \
python tgap2.py submit --tags tmpl14 --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --tie ../out/t14/tie_tmpl14.npz --out ../submissions/tgap_tmpl14.csv 2>&1 | grep -v "^params"
echo FINISH_DONE
