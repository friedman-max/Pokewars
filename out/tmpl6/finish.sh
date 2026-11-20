#!/bin/bash
# wait for test refit procs, re-run chain (resumes / confirms), then build tmpl6 source and submission
cd /home/user/Pokewars/src
while pgrep -f "tmpl6_run.py test" >/dev/null; do sleep 120; done
bash ../out/tmpl6/chain_test.sh
python tmpl6_eval.py --cfg a2 --tag tmpl6 --lam 1.2 --beta 0.45 --clip 7 && \
python tgap2.py fit --tags cnn1,cnn2a,cnn3a,knn2b,tmpl6 && \
python tgap2.py held --tags cnn1,cnn2a,cnn3a,knn2b,tmpl6 --as 1.0 --Ts 0.9,1.0,1.1 --hpseudo ../out/pseudo3/v3_noheld_top.npz && \
python tgap2.py submit --tags cnn1,cnn2a,cnn3a,knn2b,tmpl6 --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --out ../submissions/tgap_tmpl6.csv
echo FINISH_RC=$? 
