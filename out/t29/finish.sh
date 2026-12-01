#!/bin/bash
# t29: tmpl29 = tmpl26 (tmpl20 posteriors + out/t25/all_h10_M.npy, alpha_s 0.8) + unlabeled-train exclusion log-weight floored at -4
#      (--ufloor 4: each class pair's summed log(1-P) from the unl pseudo beliefs (v3_top, k 8) is clipped at -4, i.e. weight >= e^-4).
# Posteriors: probs/tmpl29p_* = copies of tmpl20 (PTAG overrides, e.g. t28 posteriors: PTAG=tmpl28p TAG=tmpl29b bash out/t29/finish.sh).
# Study logs: out/t29/*.log (src/t29_comb.py grid / trow / shrink / order).
export OMP_NUM_THREADS=4
PTAG=${PTAG:-tmpl29p}; TAG=${TAG:-tmpl29}
cd /home/user/Pokewars/src
if [ "$PTAG" = tmpl29p ]; then for s in unl test; do for x in _top32.npz _names.csv; do cp ../probs/tmpl20_$s$x ../probs/tmpl29p_$s$x; done; done; fi
python -I t29_comb.py grid --ptag $PTAG --ufloor 4 --grid "0.8:0.8:1.0:8:1.0"           # held check (tmpl20: 0.4292 (0.4339/0.4244))
python -I t29_comb.py build --ptag $PTAG --tag $TAG --M ../out/t25/all_h10_M.npy --ufloor 4 --base 0.8:1.0:8:1.0
