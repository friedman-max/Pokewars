# Colab GPU worker: bundle -> runtime -> train -> collect -> push

Goal: train extra CNNs (cnn7a recipe: WRN + tier generator from `src/gen_model.py`, ±90° rotation aug, val-selected TTA)
on Colab GPUs and hand the outputs to the cloud session through branch `colab-gpu`.
Rules: never submit to Kaggle, never push to `main-i3ksd7`, never print or commit `kaggle.json` / tokens,
**always stop the runtime when a run is done** (idle runtimes burn compute units).

Files here:
- `train.py`: standalone trainer (CLI version of `kaggle/cnn7a/kernel.py`, same outputs). `python train.py -h` lists all flags.
- `make_bundle.sh`: packs every input `train.py` needs into one ~400 MB file.
- `collect.sh`: copies a finished run into `probs/<tag>_*` and checks the format.

## 0. Once, locally: build the data bundle
After `scripts/setup_local.sh` (which creates `data/images/*_u8.npy`):
```bash
bash colab/make_bundle.sh            # -> out/bundle/pokewars_data.tar.gz (~400 MB)
```
It contains `train.csv test.csv {train,test}_u8.npy {train,test}_names.txt` (competition data),
`pseudo_labels.csv` (= `kaggle/pseudo_ds3` = Kaggle dataset `friedmanmaxcornell/pokewars-v4-pseudo-labels`, which cnn7a reads),
`masks.npz variants.json form_mix.json` (= `kaggle/sprite_masks_ds` = `friedmanmaxcornell/pokewars-sprite-masks`),
`train.py`, and `SHA256SUMS`.

Get it into Colab, one of these ways:
- **A. Google Drive (recommended).** Upload `out/bundle/pokewars_data.tar.gz` to `My Drive/pokewars/` (drive.google.com
  upload, or Google Drive for desktop: copy it into the synced folder). Run outputs also go to Drive, which is what makes
  `--resume` after preemption work and how the results get back to this machine.
- **B. Kaggle API inside Colab** (no upload needed; slower). In Colab, add Secrets `KAGGLE_USERNAME` and `KAGGLE_KEY`
  (key icon in the left bar; values from `~/.kaggle/kaggle.json`; the user does this, never paste the key into a cell or chat). Then:
  ```python
  import os; from google.colab import userdata
  os.environ['KAGGLE_USERNAME'] = userdata.get('KAGGLE_USERNAME'); os.environ['KAGGLE_KEY'] = userdata.get('KAGGLE_KEY')
  !pip -q install kaggle
  !mkdir -p /content/data /content/raw
  !kaggle competitions download -c cs-3780-5780-fa-26-the-pokewar -p /content/raw -q
  !kaggle datasets download friedmanmaxcornell/pokewars-v4-pseudo-labels -p /content/data --unzip -q
  !kaggle datasets download friedmanmaxcornell/pokewars-sprite-masks -p /content/data --unzip -q
  !cd /content/raw && unzip -o -q '*.zip' '*.csv' -d /content/data   # train.csv / test.csv (may land in a subfolder: train.py searches data/ too)
  ```
  then pack the PNGs into `/content/data/{train,test}_u8.npy` with `src/pack_images.py` (upload it, or paste it into a
  `%%writefile /content/pack_images.py` cell): `!python /content/pack_images.py /content/raw/*.zip /content/data`,
  and upload `colab/train.py` to `/content/data/train.py`. Option B still needs Drive (or `files.download`) to get the outputs back.

If you edit `train.py`, either rebuild the bundle or upload just the new `train.py` to `My Drive/pokewars/train.py`
and copy it over `/content/data/train.py` after extracting.

## 1. Start a GPU runtime
Colab notebook -> Runtime -> Change runtime type -> GPU (L4 or A100; see the queue below). If a `colab` CLI is available
locally (e.g. `colab new --gpu A100`) it can be used instead; it is not verified here. Check the GPU and the unit burn
rate shown in the Resources panel before starting a long run.

## 2. Setup cell (every new runtime, incl. after preemption)
```python
from google.colab import drive; drive.mount('/content/drive')
!nvidia-smi --query-gpu=name,memory.total --format=csv
!mkdir -p /content/data && cp /content/drive/MyDrive/pokewars/pokewars_data.tar.gz /content/ && tar -xzf /content/pokewars_data.tar.gz -C /content/data
!cd /content/data && sha256sum -c --quiet SHA256SUMS && echo bundle OK
# optional newer train.py: !cp /content/drive/MyDrive/pokewars/train.py /content/data/train.py
```
Keep the data on the VM's local disk (`/content/data`); only `--out` goes to Drive.

## 3. Launch a run (background, so cells stay free for polling)
```python
import subprocess, os, threading
TAG = 'colab1'
OUT = f'/content/drive/MyDrive/pokewars/runs/{TAG}'; os.makedirs(OUT, exist_ok=True)
ARGS = '--seed 1 --arch wrn16_8 --budget_h 6'          # from the queue below
p = subprocess.Popen(f'python -u /content/data/train.py --data /content/data --out {OUT} {ARGS} --resume > {OUT}/stdout.txt 2>&1', shell=True)

def _stop_when_done():                                # auto-stop: saves units if the run ends unattended
    p.wait()
    from google.colab import drive, runtime
    drive.flush_and_unmount(); runtime.unassign()
threading.Thread(target=_stop_when_done, daemon=True).start()
```
Always pass `--resume` (harmless on a fresh `--out`). Poll with `!tail -n 5 {OUT}/train.log`. The auto-stop thread is
untested; if the runtime is still connected after `done ... VAL_ACC` appears in the log, stop it yourself
(Runtime -> Disconnect and delete runtime, or `from google.colab import runtime; runtime.unassign()`).

What `train.py` does on its own:
- GPU auto-detection: bf16 autocast on A100/L4 (capability ≥ 8), fp16 + GradScaler on T4/V100, TF32 on.
  Batch 512 (lr 0.2·bs/256), or 256 for >20M-parameter nets on GPUs with <20 GB. Override with `--batch`, `--amp`, `--lr`.
- Wall-clock budget `--budget_h` covers data loading, training and inference. After the second epoch it prints
  `epoch Ns; ... time allows ~K epochs`; the cosine schedule then follows elapsed time. Check that line: if K is
  below ~20, give the run more hours or use a faster GPU.
- Checkpoints to `OUT/ckpt.pt` every `--ckpt_min` (15) minutes. **After a preemption:** new runtime, step 2, then rerun
  step 3 unchanged. The run continues from the last checkpoint, and time lost since that checkpoint is not charged to the budget.
  `--arch/--width/--seed/--syn_frac` must match the checkpoint. The checkpoint is deleted after success (`--keep_ckpt` keeps it).
- `--compile` (torch.compile) may speed up long A100/L4 runs; it adds a few minutes of compile time at the start. Test it on a short run first.
- At the end it picks EMA vs raw weights and the TTA view set by val accuracy, then writes `test_top32.npz`,
  `unl_top32.npz`, `test_names.csv`, `unl_names.csv`, `val_logp.npy`, `val_y.npy` (same format as the Kaggle
  kernels), plus `net.pt`, `run.json`, `train.log`. The last log line reads `done <s>  VAL_ACC 0.xxxx (<weights> <tta>)`.

## 4. Collect, commit, push (locally)
Get the run folder `My Drive/pokewars/runs/<tag>/` onto this machine: through the Google Drive for desktop folder
(macOS: `~/Library/CloudStorage/GoogleDrive-*/My Drive/pokewars/runs/<tag>`), by downloading the folder from
drive.google.com, or, before stopping the runtime, with `!cd {OUT}/.. && zip -r /content/{TAG}.zip {TAG} -x '*.pt'` and
`from google.colab import files; files.download(f'/content/{TAG}.zip')`. You do not need `net.pt`/`ckpt.pt` locally.
```bash
bash colab/collect.sh colab1 /path/to/runs/colab1     # -> probs/colab1_{test,unl}_top32.npz, _{test,unl}_names.csv, _val_logp.npy, _val_y.npy
git add probs/colab1_* && git commit -m "colab1: wrn16_8 seed 1 (cnn7a recipe), val TTA acc 0.9xxx, L4 6h"
git push -u origin colab-gpu
```
`out/<tag>/` gets the log and `run.json`. `out/` is git-ignored, so the val files are committed as `probs/<tag>_val_*.npy`.
Then confirm the runtime is gone (Colab -> Runtime -> Manage sessions shows nothing).

## 5. Experiment queue (≈200 units/month; ranked by expected value)
Unit rates are estimates (A100 ≈ 5–7 u/h, L4 ≈ 1.5–2.5 u/h, T4 ≈ 1–2 u/h); check the real rate in the Resources panel.
Reference: on Kaggle 2×T4, cnn6a/cnn7a (WRN-16-8, 50% synthetic) needed ~960 s/epoch and got ~23 epochs in 7 h.
Expect roughly ~700 s/epoch on L4 and ~250–350 s/epoch on A100, then correct the estimates with the run's own `epoch Ns` line.
Reference val TTA accuracies (7 per class): cnn4a 0.951, cnn4b 0.946, cnn6a 0.935. Compare with cnn7a once the cloud session collects it.

| # | tag | args | GPU | est. units | why |
|---|-----|------|-----|-----------|-----|
| 1 | colab1 | `--seed 1 --budget_h 6` | L4 | 10–15 | cnn7a recipe, new seed: cheapest way to get a second ±90-aware model for the pool. |
| 2 | colab2 | `--seed 2 --budget_h 3.5` | A100 | 18–25 | Same net with roughly 2× cnn7a's epochs (~40–50): tests whether cnn7a was under-trained (it got ~23 epochs). |
| 3 | colab3 | `--arch wrn28_10 --seed 3 --budget_h 6` | A100 | 30–42 | Wider/deeper net (36M params, ~3.4× the FLOPs of WRN-16-8). Run it only if #2 beats #1 on val, i.e. capacity/compute pays off. |
| 4 | colab4 | best of #1–3 with `--p_rot 0.6` (or `--syn_frac 0.35`) | L4/A100 | 10–25 | Augmentation ablation aimed at the hard tier (T3, ±90°). Choose based on the cloud session's held error analysis. |
| 5 | colab5+ | more seeds of the best config | L4 | 10–15 each | Seed ensembles; diminishing returns after 2–3. |

Rows 1–3 total about 60–80 units, which leaves a reserve for reruns after preemption and for #4/#5.
After each run, push and let the cloud session evaluate on held data before spending more units. A model that adds nothing
to the held pool (as with cnn4a/cnn4b/cnn6a) is a reason to change the recipe, not to rerun it with another seed.
Never leave a runtime idle: stop it as soon as the outputs are on Drive.

## Smoke test (CPU, ~10 min, no GPU needed)
```bash
python -I colab/train.py --smoke --data . --out /tmp/pw_smoke --threads 4    # repo-root layout
```
