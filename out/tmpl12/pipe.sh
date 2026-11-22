#!/bin/bash
# tmpl12: GPU deep search on in-gap pairs (gap 20 of the tmpl10g/a2gx fits; src/tmpl12_data.py -> kaggle/tgpu/ds/deep_*.npz):
#  coarse top-24 over ALL variants minus fitted starts (best 12 new) + 6+2 jitter starts around the pair's best fits; a2 refit.
#  merge onto out/tmpl10g/a2gx -> out/tmpl12/a2gxd; build tmpl12d (tmpl9 recipe) + 2-source pool (tmpl10_pool --save) + held.
cd /home/user/Pokewars
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NT=2
K=friedmanmaxcornell/pokewars-tgpu; DS=friedmanmaxcornell/pokewars-tgpu-inputs; D=out/tmpl12/k; O=out/tmpl12
JOBS="deep:held:a2:R24:N12:P4,deep:test:a2:R24:N12:P4"
if [ ! -f $O/ds_pushed ]; then
  kaggle datasets version -p kaggle/tgpu/ds -m "tmpl12 deep_* in-gap pairs" 2>&1 | grep -v -i token | tail -2
  date -u > $O/ds_pushed; sleep 120
fi
for i in $(seq 60); do s=$(kaggle datasets status $DS 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) dataset $s"
  case "$s" in *ready*) break;; esac; sleep 60; done
if [ ! -f $O/k_pushed ]; then
  bash kaggle/tgpu/build.sh "$JOBS"
  kaggle kernels push -p kaggle/tgpu --accelerator NvidiaTeslaT4 -t 21600 > $O/push.out 2>&1; rc=$?
  grep -v -i token $O/push.out
  if [ $rc -ne 0 ] || grep -qi "error\|quota\|exceed" $O/push.out; then echo PUSH_FAILED; exit 1; fi
  date -u > $O/k_pushed; sleep 600
fi
while true; do
  s=$(kaggle kernels status $K 2>&1 | grep -v -i token | tail -1); echo "$(date -u +%H:%M) $s"
  case "$s" in *COMPLETE*|*complete*) break;; *ERROR*|*error*|*CANCEL*|*cancel*) echo KERNEL_FAILED; break;; esac; sleep 600; done
J=deep_test_a2_R24_N12_P4
[ -f $D/$J.npz ] || { mkdir -p $D && kaggle kernels output $K -p $D 2>&1 | grep -v -i token | tail -3; }
ls -la $D; grep -h "JOB\|coarse\|gpus\|OOM\|Error\|Traceback" $D/*.log 2>/dev/null | head -20
cd src
for s in held test; do f=../$D/deep_${s}_a2_R24_N12_P4.npz
  [ -f $f ] && [ ! -f ../out/tgpu/t12_deep/${s}_000.npz ] && python -I tgpu_eval.py import --job $f --name t12_deep; done
python -I - <<'PY' || exit 1
import numpy as np, glob, os
R = '../out/'; os.makedirs(R + 'tmpl12/a2gxd', exist_ok=True); n = 0
for f in sorted(glob.glob(R + 'tmpl10g/a2gx/*_[0-9][0-9][0-9].npz')):
    b = os.path.basename(f); e = R + 'tgpu/t12_deep/' + b
    if not os.path.exists(e): print('MISSING', e); continue
    base = np.load(f); z = np.load(e); assert np.array_equal(base['ix'], z['ix'])
    ks = [k for k in base.files if k != 'ix']
    np.savez(R + 'tmpl12/a2gxd/' + b, ix=base['ix'], **{k: np.concatenate([base[k], z[k].astype(base[k].dtype)]) for k in ks}); n += 1
print('merged a2gxd', n, 'chunks')
PY
python -I tmpl9_eval.py --root tmpl12 --cfg a2gxd --tag tmpl12d --lam 1.2 --beta 0.5 --clip 7 --bt 0.9 --bk 2 --pen as_=200 --newpen 0,0,0,1,1,0,0 2>&1 | tail -4 && \
python tmpl10_pool.py --tags tmpl12d --variants std --Ts 1.0 --save 2>&1 | tail -2 && \
python tgap2.py held --tags tmpl12d --as 1.0 --Ts 0.9,1.0,1.1 --hpseudo ../out/pseudo3/v3_noheld_top.npz 2>&1 | grep "a_s"
echo PIPE_DONE
