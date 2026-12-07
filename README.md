# Pokéwars

Kaggle: [CS 3780/5780 Fa26 Pokéwars](https://www.kaggle.com/competitions/cs-3780-5780-fa-26-the-pokewar).
Metric: `score = 100 * (1 - RMSE / 4.3829)`. Score 90 needs RMSE < 0.438.

## Current best: public 90.545 (`submissions/tgap_t32.csv`)
Held-out RMSE 0.4357. It is the tmpl25 recipe with an 18-seed matrix that includes the weather simulator. Other submissions: tmpl25 90.544, tmpl23 90.537, tmpl22 90.523, tmpl21 90.47, tmpl30 90.446 and tmpl29 90.427.

## Where to read
- **[`POKEWARS_REPLICATION_PROMPT.md`](POKEWARS_REPLICATION_PROMPT.md)**: a self-contained write-up of the full method. It covers the data, the hidden structure of the game, every pipeline stage with measured gains, what failed, and the traps. It is written so it can be handed to a fresh agent as a prompt.
- **[`STATUS.md`](STATUS.md)**: a chronological lab notebook of every experiment (t13–t30 and earlier), with exact commands, logs and held/public scores.

## Pipeline in one paragraph
**Recognition.**
- A CNN committee (including a synthetic-trained WRN-28-10) proposes candidate species.
- A generative template fitter renders each candidate's PokéAPI sprite silhouettes under the fitted corruption model and scores them by likelihood. That model covers flip, ±90° rotation, affine transforms, blur, levels, noise, salt-and-pepper and random erasing.
- A cross-fitted conditional-logit re-ranker combines committee, template, pose and residual features into top-32 posteriors (99.17% held top-1).

**Matchup matrix.** An antisymmetric MLP over species embeddings, PokéAPI stats and types, a hidden 5-class cyclic factor, and a reverse-engineered KO-race simulator as a feature. It is trained on labeled battles plus belief-propagation pseudo-labeled unlabeled battles, averaged over 10 seeds.

**Prediction.** The expected matchup value over the two images' pair posteriors, with soft exclusion of impossible pairs:
- the first class id is always below the second
- a species pair never repeats across labeled train, unlabeled train and test

## Layout
- `src/`: all code. The t-numbered scripts match the STATUS.md sections. The current build is `t21_build.py` / `t29_comb.py`. Held scoring is `t19_mat.py` / `t29_comb.py`.
- `kaggle/`: GPU kernels (template fitter `tgpu`, CNN training, specialists).
- `submissions/`: every submission CSV built.
- `probs/`: top-32 sparse posteriors (some are git-ignored for size).
- `models/`: small matrices.
- `data/`: competition CSVs, PokéAPI tables and `class_to_dex.npy`. The packed images are git-ignored.
- `out/`: large intermediate fits, matrices and logs. Git-ignored except a few force-added scripts and logs.

## Notes
- Uses external PokéAPI sprites and data, disclosed in the course supplement form.
- Kaggle credentials are not in the repo.
- Never load dense 160000×1025 arrays; everything uses top-32 sparse files.
