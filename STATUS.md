# Working status (handoff)

Goal: public score > 90 (RMSE < 0.438). User authorized autonomous iteration and up to 20 Kaggle submissions/day.
Stay well under the user's weekly usage limit (they set a max of 80%).

## Best so far
Public **78.42** (`submissions/best_78.42_A_hyb_T07.csv`): committee posteriors at T=0.7, `models/matrix_ens_abd.npy`, pair mask.
Held RMSE of that pipeline is 0.930 (`cd src && python evaluate_held.py`).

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
