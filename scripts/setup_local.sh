#!/usr/bin/env bash
# One-shot local setup for the Colab GPU worker session (macOS/Linux).
# Prereqs: Node 18+, Python 3.10+, and ~/.kaggle/kaggle.json (kaggle.com -> Settings -> API -> Create New Token).
set -euo pipefail
command -v claude >/dev/null || npm install -g @anthropic-ai/claude-code
pip install -q kaggle uv numpy pillow torch
[ -f ~/.kaggle/kaggle.json ] || { echo "Missing ~/.kaggle/kaggle.json - download it from kaggle.com Settings -> API, then rerun."; exit 1; }
chmod 600 ~/.kaggle/kaggle.json
[ -d pokewars ] || git clone https://github.com/friedman-max/pokewars.git
cd pokewars
git fetch origin colab-gpu && git checkout colab-gpu
mkdir -p data/raw data/images
[ -f data/raw/cs-3780-5780-fa-26-the-pokewar.zip ] || kaggle competitions download -c cs-3780-5780-fa-26-the-pokewar -p data/raw
unzip -o -q data/raw/cs-3780-5780-fa-26-the-pokewar.zip '*.csv' -d data/ || true
python -I src/pack_images.py data/raw/cs-3780-5780-fa-26-the-pokewar.zip data/images
bash colab/make_bundle.sh
claude mcp list | grep -q colab || claude mcp add colab -- uvx git+https://github.com/googlecolab/colab-mcp
echo; echo "Setup done. Upload out/bundle/pokewars_data.tar.gz to Google Drive: My Drive/pokewars/ (see colab/README.md)."; echo "Then open a Colab notebook with a GPU runtime and run:"
echo "  cd pokewars && claude \"\$(cat scripts/colab_worker_prompt.txt)\""
