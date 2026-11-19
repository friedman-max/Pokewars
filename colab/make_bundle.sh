#!/usr/bin/env bash
# Pack exactly the inputs colab/train.py needs into ONE file (default out/bundle/pokewars_data.tar.gz, ~0.3 GB):
#   train.csv test.csv                         <- data/ (competition CSVs, tracked in git)
#   train_u8.npy train_names.txt               <- data/images/ (made by: python -I src/pack_images.py <competition zip> data/images)
#   test_u8.npy  test_names.txt
#   pseudo_labels.csv                          <- kaggle/pseudo_ds3/   (= Kaggle dataset friedmanmaxcornell/pokewars-v4-pseudo-labels, what cnn7a reads)
#   masks.npz variants.json form_mix.json      <- kaggle/sprite_masks_ds/ (= friedmanmaxcornell/pokewars-sprite-masks)
#   train.py                                   <- colab/train.py (convenience copy; upload a newer train.py separately if you edit it)
# Usage (from anywhere inside the repo):  bash colab/make_bundle.sh [OUT_FILE]
# In Colab:  mkdir -p /content/data && tar -xzf pokewars_data.tar.gz -C /content/data
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
OUT=${1:-out/bundle/pokewars_data.tar.gz}
for f in data/images/train_u8.npy data/images/test_u8.npy; do
  [ -f "$f" ] || { echo "missing $f - run: python -I src/pack_images.py data/raw/cs-3780-5780-fa-26-the-pokewar.zip data/images" >&2; exit 1; }
done
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
ln -s "$PWD"/data/train.csv "$PWD"/data/test.csv "$STAGE"/
ln -s "$PWD"/data/images/{train,test}_u8.npy "$PWD"/data/images/{train,test}_names.txt "$STAGE"/
ln -s "$PWD"/kaggle/pseudo_ds3/pseudo_labels.csv "$STAGE"/
ln -s "$PWD"/kaggle/sprite_masks_ds/{masks.npz,variants.json,form_mix.json} "$STAGE"/
ln -s "$PWD"/colab/train.py "$STAGE"/
mkdir -p "$(dirname "$OUT")"
SUMS=$(mktemp); ( cd "$STAGE" && { sha256sum ./* 2>/dev/null || shasum -a 256 ./*; } ) > "$SUMS"; mv "$SUMS" "$STAGE"/SHA256SUMS
tar -czhf "$OUT" -C "$STAGE" .
ls -lh "$OUT"
echo "Bundle ready: $OUT  (contents: $(tar -tzf "$OUT" | tr '\n' ' '))"
