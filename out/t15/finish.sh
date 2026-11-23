#!/bin/bash
# tmpl15 = tmpl14 pool (committee + tmpl12 template source, finizen/palafin-zero tie split) + learned candidate re-ranker
# (src/t15_rerank.py: conditional logit over the pooled top-12 with template-gap / pose / look-alike features, trained on held
# images with v3 pseudo truth conf > 0.9; held posterior = 5-fold component cross-fit averaged over 20 fold seeds, test = all-held model).
# Needs probs/tmpl14_* + out/t14/tie_tmpl14.npz (bash out/t14/finish.sh) and out/tmpl12/a2gxd fits. CPU only, ~15 min.
set -e
cd /home/user/Pokewars/src
python -I t13_erran.py cache --tags tmpl14
python -I t15_rerank.py feats --K 12
python -I t15_rerank.py build --tag tmpl15 --set base,pose,look --l2 0.003 --conf 0.9 --nseed 20 --Ts 1.1 2>&1 | grep -v "^{'mode\|mapped"
echo FINISH_DONE
