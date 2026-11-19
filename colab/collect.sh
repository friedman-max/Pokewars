#!/usr/bin/env bash
# Copy one finished Colab run into the repo:  bash colab/collect.sh <tag> <run_dir>
#   <run_dir> = the --out folder of colab/train.py, downloaded/synced from Google Drive (has run.json, test_top32.npz, ...)
# Writes probs/<tag>_{test,unl}_top32.npz, probs/<tag>_{test,unl}_names.csv, probs/<tag>_val_logp.npy, probs/<tag>_val_y.npy
# (all committed) and a full copy (minus weights/checkpoints) in out/<tag>/ (git-ignored). Prints the val accuracy.
set -euo pipefail
TAG=$1; RUN=$2
cd "$(git rev-parse --show-toplevel)"
for f in test_top32.npz unl_top32.npz test_names.csv unl_names.csv val_logp.npy val_y.npy run.json; do
  [ -f "$RUN/$f" ] || { echo "missing $RUN/$f (run not finished?)" >&2; exit 1; }
done
mkdir -p probs out/"$TAG"
for f in test_top32.npz unl_top32.npz test_names.csv unl_names.csv val_logp.npy val_y.npy; do cp "$RUN/$f" "probs/${TAG}_$f"; done
for f in "$RUN"/*; do case "$f" in *.pt|*.tmp) ;; *) cp "$f" out/"$TAG"/ ;; esac; done
python3 -I - "$TAG" <<'PY'
import sys, json, numpy as np
t = sys.argv[1]; r = json.load(open(f'out/{t}/run.json'))
z = np.load(f'probs/{t}_test_top32.npz'); u = np.load(f'probs/{t}_unl_top32.npz')
lp = np.load(f'probs/{t}_val_logp.npy').astype(np.float32); y = np.load(f'probs/{t}_val_y.npy')
assert z['idx'].shape == (160000, 32) and z['idx'].dtype == np.int16 and z['logp'].dtype == np.float16, 'unexpected test_top32 format'
acc = (lp.argmax(1) == y).mean()
print(f"{t}: arch {r['args']['arch']} seed {r['args']['seed']} gpu {r['gpu']} epochs {r['epochs']} {r['seconds']/3600:.2f}h | "
      f"val acc {acc:.4f} (TTA {r['weights']} {r['tta']}) | test {z['idx'].shape} unl {u['idx'].shape}")
PY
echo "Next: git add probs/${TAG}_* && git commit -m \"${TAG}: <arch> seed <s>, val TTA acc <acc>\" && git push -u origin colab-gpu"
