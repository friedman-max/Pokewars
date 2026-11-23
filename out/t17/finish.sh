#!/bin/bash
# tmpl17 = tmpl16 re-ranker (K24, member features, conf 0.75, L2 0.003, T 1.0, 20 fold seeds, tmpl14 tie split 0.5) + per-candidate
# residual features at the fitted pose (src/t17_resid.py: unexplained dark mass outside the rendered mask, missing body mass, missing
# mass outside the best erasure-like box; set resid:ex+mi+mb). CPU only, ~25 min.
# Needs probs/tmpl14_* + out/t14/tie_tmpl14.npz (bash out/t14/finish.sh), out/tmpl12/a2gxd fits, probs/{cnn*,knn2b}_*, submissions/tgap_tmpl16.csv.
set -e
cd /home/user/Pokewars/src
python -I t13_erran.py cache --tags tmpl14
python -I t16_rerank.py feats --K 24
python -I t17_resid.py
python -I t17_rerank.py build --tag tmpl17 --nseed 20 --cfg '{"set": "base,pose,look,memb,resid:ex+mi+mb", "K": 24, "l2": 0.003, "conf": 0.75, "Ts": [1.0]}' 2>&1 | grep -v "^{'mode\|mapped"
echo FINISH_DONE
