# Pokéwars (slim)

Kaggle: [CS 3780/5780 Fa26 Pokéwars](https://www.kaggle.com/competitions/cs-3780-5780-fa-26-the-pokewar).
Metric: `score = 100 * (1 - RMSE / 4.3829)`. A score of 90 needs RMSE < 0.438.

This is a slimmed copy of `OneDrive/Documents/ChatGPT/Pokéwars!`. That folder (389k images plus
GB-scale arrays) is kept as the archive. Dense 160000×1025 probability arrays were replaced by
top-32 sparse versions, and every script here runs in a few hundred MB of RAM.

## Current best: public 78.42 (`submissions/best_78.42_A_hyb_T07.csv`)
The previous best was 76.37.

How a prediction is built:
1. **Matchup matrix** `models/matrix_ens_abd.npy` (1025×1025, `M[i,j]` = expected result when class i is image 1).
   It is an ensemble of 3 runs of `src/hyb.py`, which uses three inputs:
   - learned per-class embeddings,
   - the real PokéAPI stats and types (via the vision-derived class→Pokédex map `data/class_to_dex.npy`),
   - type-effectiveness and damage-race pair features,
   fed into an antisymmetric MLP. **Held-out RMSE given true IDs is 0.21**; the old low-rank model got 0.72.
2. **Identity posteriors** `probs/committee_*_top32.npz` come from the old DINO/Tiny/CNN/SigLIP committee
   (about 96.5% top-1). They are sharpened with temperature T=0.7.
3. **Expected result** over class pairs, restricted to pairs with i<j that are not already in labeled
   train. Every train pair has id1<id2 and pairs never repeat.

## Key facts learned
- Results are `10 * wins / 2048` simulated battles, so they are nearly deterministic per class pair.
- A Bradley-Terry strength model alone gets RMSE 3.65: the game is strongly intransitive (type-driven).
- Real types and stats matter, but only combined with learned embeddings (features alone get 3.1, embeddings alone ~1.9 untuned).
- Classes are exactly balanced: 157 labeled and 67 unlabeled train images per class, and 156–157 per class in test.
  However, Sinkhorn balancing of test posteriors **hurt** (public 75.44), so it is not used.
- Held set (`evaluate_held.py`, 12k unlabeled-ID train battles) tracks the public LB well:
  0.933 held RMSE vs. public 78.42 (≈0.946).
- **The bottleneck is now recognition.** Given true IDs the RMSE is 0.21; end-to-end it is ~0.94,
  so nearly all remaining error is misidentified images.

## Next step in progress
`kaggle/cnn_kernel/` trains a CIFAR-style ResNet18 on Kaggle's free GPU (`kaggle kernels push -p kaggle/cnn_kernel`).
Run 1 reached 93.8% val accuracy and was still improving at 60 epochs. Its outputs are in `probs/cnn1_*`.
To test pooling it with the committee:

    cd src && python evaluate_held.py cnn1

**Result (held RMSE, lower is better):** the committee alone at T=0.7 gets 0.930. The CNN alone gets 1.506.
Pooled with the committee it gets 0.935 / 0.955 / 1.018 at committee weight 0.85 / 0.7 / 0.5.
The CNN hurts at every weight, so it was not submitted. A new image model must roughly match the
committee (~96.5%) on its own before pooling helps.

Ideas, roughly in priority order:
- Train longer (120+ epochs) and/or wider.
- Pseudo-label the 68,675 unlabeled train images by combining their battle results with the matrix.
  This is accurate because the matrix error is only 0.21 given IDs, and it adds 43% more training images.
- Ensemble several CNN seeds with the committee.

## Layout
- `src/feat.py`, `src/hyb.py`: matchup model (train with `python hyb.py --D 64 --H 384 --ep 60 --full 1 --out NAME`).
- `src/pipeline.py`: sparse, low-memory prediction.
- `src/evaluate_held.py`: held-battle evaluation.
- `src/make_submission.py`: writes a submission CSV.
- `src/topk.py`: compresses a dense log-prob array.
- `data/`: competition CSVs (git-ignored) and PokéAPI tables. Images are not copied; the Kaggle kernel reads them on Kaggle.

Submit (20/day limit):

    python -m kaggle.cli competitions submit cs-3780-5780-fa-26-the-pokewar -f FILE -m "msg"
