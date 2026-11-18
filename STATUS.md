# Working status (handoff)

Goal: public score > 90 (RMSE < 0.438). User authorized autonomous iteration and up to 20 Kaggle submissions/day.
Stay well under the user's weekly usage limit (they set a max of 80%).

## Best so far
Public **79.83** (`submissions/ps_mat_excl90_T08.csv`): `python make_submission.py OUT --pseudo pseudo_cc.npz --excl 0.9 --matrix matrix_ens_ps.npy --T 0.8`.
`models/matrix_ens_ps.npy` = mean of 3 `hyb.py --full 1 --pseudo ../out/pseudo_cc.npz --keep_held 1` seeds (held-clean version: held 0.885, `matrix_held.py`). Earlier: 79.40 with the old matrix.
(Needs `out/pseudo_cc.npz`: `python pseudo.py --prior cnn+committee --out ../out/pseudo_cc.npz`, takes ~7 s.)
Held 0.894 (`python excl_held.py`). The previous 78.42 pipeline had held 0.930.

## 2026-11-18 session 2 findings
- **Class pairs never repeat anywhere in train, unlabeled battles included**: only 0.007% of confident pseudo pairs hit a labeled pair, and 0.05% repeat among themselves.
  So `known_mask(pseudo, 0.99)` also removes pseudo-labeled unlabeled pairs.
  Held 0.930 → 0.901 (`mask_held.py`, held rows excluded, leak-free via `pseudo.py --exclude_held 1`). Public 78.42 → **79.39**.
- `predict_excl`: also excludes confident pairs of the *other* test rows (each test image appears exactly once).
  Held 0.901 → 0.894. Public only 79.39 → 79.40.
- **Test is probably NOT class-balanced.** Per-class counts of committee argmax on test have std 11.6.
  That is about what multinomial sampling gives (√156 ≈ 12.5); exact 156/157 balance plus 2–3% errors would give about 3–8.
  That explains the Sinkhorn failure on public (75.44). Sinkhorn on held with pseudo-count targets looks great (0.87), but that is target leakage. Don't use Sinkhorn on test.
- Matrix + pseudo-labeled battles (`hyb.py --pseudo ...`, +58.5k rows): true-ID val RMSE 0.212 → 0.184. End-to-end held for a single model goes 0.897 → 0.891.
- The Kaggle API was blocked by the network policy at session start but works now. The `kaggle` CLI (2.x) is pip-installed with KAGGLE_API_TOKEN, and torch CPU is pip-installed.

## Done / learned (see README for more)
- Matchup matrix given true IDs: RMSE 0.21. Recognition is the bottleneck.
- CNN1 (93.8% val, `probs/cnn1_*`) pooled with the committee: no gain (held 0.935 at best).
- `src/pseudo.py`: labels unlabeled TRAIN images using battle results + matrix.
  It agrees with the committee 96.7% overall and 99.9% where the committee is confident.
  45,892 confident labels, held images excluded, are uploaded as Kaggle dataset
  `friedmanmaxcornell/pokewars-v2-pseudo-labels` (`kaggle/pseudo_ds/pseudo_labels.csv`).
- `src/balance_test.py`: Sinkhorn balancing on the exactly balanced unlabeled pool (67/class) lifts accuracy 95.6% → 96.0% at T=0.5.
  Test is balanced at 156/157 per class. The earlier public Sinkhorn try (75.44) used T=0.7 sharpening followed by T2=1 and is worth redoing carefully.

## In flight
Two private Kaggle GPU kernels were launched 2026-11-18. Each trains on labeled data plus pseudo-labels for 120 epochs:
- `friedmanmaxcornell/pokewars-v2-cnn2a` (ResNet18, width 64)
- `friedmanmaxcornell/pokewars-v2-cnn2b` (width 96)

To collect results, run `python -m kaggle.cli kernels status <ref>`, then `kernels output <ref> -p out/cnn2a`.
Then convert with `python src/topk.py out/cnn2a/test_logp.npy probs/cnn2a_test_top32.npz`, do the same for `unl_logp.npy` → `probs/cnn2a_unl_top32.npz`,
and copy `unl_names.csv` → `probs/cnn2a_unl_names.csv`. Finally run `cd src && python evaluate_held.py cnn2a`.
Submit (`make_submission.py --cnn cnn2a --wc W`) only if held RMSE beats 0.930.

## Next ideas
1. Pool the cnn2 models with the committee. Retrain the CNN with committee+CNN priors for even better pseudo-labels (iterate).
2. Class balancing on test posteriors (sparse Sinkhorn, validated on the unlabeled pool).
3. Matrix: retrain `hyb.py` adding pseudo-labeled unlabeled battles (~75k more pairs).

Kaggle credentials are NOT in the repo. A cloud session needs `KAGGLE_USERNAME` / `KAGGLE_KEY` set as environment secrets.
Keep memory low: never load dense 160000×1025 arrays; use the top-32 files.

## Session 2: tried, no gain
- Re-running pseudo.py with the new matrix (`--matrix`) gave a slightly worse mask: held 0.8866 vs 0.8851. Keep `pseudo_cc.npz` (old matrix, sigma 0.4).
- CPU-side levers are now worth only ~0.01 held RMSE each. Score 90 needs ~99%+ recognition, so the GPU CNNs (cnn2a/b, still RUNNING at 20:22 UTC) are the main hope.
  Plan: pool them with the committee as the prior for pseudo.py, train a stronger next-gen CNN on more pseudo-labels, and use the new matrix in evaluate_held.py.
