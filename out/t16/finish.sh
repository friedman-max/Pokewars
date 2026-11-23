#!/bin/bash
# tmpl16 = tmpl15 re-ranker widened to the pooled top-24 + committee-member features (cnn*/knn2b mean/std/min logp, top-1 vote
# share), trained on held images with v3 pseudo conf > 0.75 (src/t16_rerank.py; t15 design otherwise). T 1.0, then tmpl14 tie split.
# Held posterior = 5-fold battle-component cross-fit averaged over 20 fold seeds; test = all-held model. CPU only, ~15 min.
# Needs probs/tmpl14_* + out/t14/tie_tmpl14.npz (bash out/t14/finish.sh), out/tmpl12/a2gxd fits, probs/{cnn*,knn2b}_*.
set -e
cd /home/user/Pokewars/src
python -I t13_erran.py cache --tags tmpl14
python -I t16_rerank.py feats --K 24
python -I t16_rerank.py build --tag tmpl16 --nseed 20 --cfg '{"set": "base,pose,look,memb", "K": 24, "l2": 0.003, "conf": 0.75, "Ts": [1.0]}' 2>&1 | grep -v "^{'mode\|mapped"
echo FINISH_DONE
