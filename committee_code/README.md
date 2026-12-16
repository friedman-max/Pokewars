# Committee image-recognition code

Original code that produced `probs/committee_test_top32.npz`, `probs/committee_held_top32.npz`,
`probs/held_index.npz` and `data/class_to_dex.npy`. Code only; data, logits and model weights are not included.

## Pipeline

1. **Six recognition models** (private Kaggle GPU kernels, `models/`). Each writes
   `test_logits.npz` and `unlabeled_validation_logits.npz` (1025-class logits):
   - `round5_focus_solver.py`: `round5_focus/model1`
   - `round3_solver.py`: `round3_gpu/model0`, plus the quarter-view TTA re-inference `round4_tta_neutral/model0`
   - `dino_retry_solver.py`: `dino_retry_gpu/model0` and `model1` (DINOv2 backbone, `vendor/dinov2`)
   - `round2_vision_solver.py`: `round2_vision_gpu/model0`

   Backbones are torchvision ConvNeXt / Swin / EfficientNet / ResNet and DINOv2.
   The solvers expected a packager to prepend battle-model checkpoints as `PRETRAINED_BLOB`; that packager was not found.
2. **Committee** (`committee/run.py`, function `committee`): weighted average of the six models'
   softmax(logits / 0.8), with weights 0.35 / 0.20 / 0.15 / 0.12 / 0.10 / 0.08 (also in
   `models/build_submission_pokenet_v7.py`). It writes `TEST_committee_logprobs.npy`,
   `held_committee_logprobs.npy` and `held_index.npz` (the held-out unlabeled-train battles: `rows`, `pair_local`, `truth`).
3. **Top-32 export**: `src/topk.py` (already in this repo) compresses those dense log-probs into
   `committee_*_top32.npz` (`idx`, `logp`).
4. **Class to Pokédex map** (`class_to_dex/run.py`, with `common/best_models.py`): writes `class_to_dex.npy`.

## Verification (2026-12-16)

- Running `src/topk.py` on the retained dense committee log-probs reproduces both `committee_*_top32.npz` files bit-for-bit.
- The retained `held_index.npz` and `class_to_dex.npy` are byte-identical (SHA-256) to the repo copies.

The scripts use the original project's folder layout (`artifacts/`, `best/source/`, `cache/`), so paths need adjusting to run them here.
