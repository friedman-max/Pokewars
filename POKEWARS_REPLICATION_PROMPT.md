# Pokéwars: complete replication brief

You are an ML engineer. Your job is to build, from scratch, a solution to the Kaggle competition **"CS 3780/5780 Fa26 Pokéwars"** (slug `cs-3780-5780-fa-26-the-pokewar`) that is at least as strong as ours. Our best public score is **90.544** (held-out RMSE 0.4358).

This document is everything we learned over ~30 experiment rounds: the data, the hidden structure of the game, the full pipeline, what helped (with measured gains), what did not help (so you don't repeat it), and the traps. Read it fully before writing code.

---

## 0. Summary

The task: predict battle results between two Pokémon shown as **heavily corrupted 32×32 grayscale silhouette images**. The prediction is two problems multiplied together:

1. **Recognition.** Which of 1025 species is each image? We reach 99.17% top-1. Nearly all remaining error comes from the ~0.8% of images we get wrong.
2. **Matchup.** Given two species, what is the expected result (0–10)? With true IDs we predict to RMSE ~0.11–0.24. Noise floor is 0.077.

The final prediction for a test row = **expected matchup value under the joint posterior over the two images' species**. Many species pairs are ruled out by structural constraints of the dataset (pair ordering, no-repeat pairs).

The biggest single wins, in rough order of size:

1. **Recognize the images with an explicit generative template model.** Render the real PokéAPI sprite silhouettes under the exact corruption process and score by likelihood. This beat every CNN we trained, by far.
2. **Pair constraints.** In training data the first id is always lower than the second, and a species pair never appears twice across labeled train, unlabeled train and test. Turn this into a soft "pair exclusion" that removes probability from impossible pairs.
3. **Pseudo-label the unlabeled train battles** with belief propagation over battle results. This adds training battles for the matrix and powers the exclusion.
4. **A hidden 5-class rock-paper-scissors factor** in the battle simulator. Found via SVD of the matchup matrix; worth a big jump in matrix quality.
5. **A reverse-engineered battle simulator** (stats, types, STAB, hidden multiplier) used as a feature of the matchup neural net.
6. **A learned candidate re-ranker** (conditional logit) combining CNN committee, template scores, fitted pose and residual features.
7. Seed-averaged ensembles everywhere.

---

## 1. Competition and data

- **Metric:** `score = 100 * (1 - RMSE / 4.3829)`. Score 90 ⇔ RMSE ≈ 0.438; 91 ⇔ RMSE ≈ 0.394. Empirically **public points ≈ 0.046 held-RMSE per point** in our current regime.
- **Submissions:** CSV `row_id,result` with `row_id` = `test-000000` … `test-079999`, one per test.csv row in order. Limit 20 per day. Pick final selections carefully.
- **`train.csv` (264,000 rows):** `noisy_image1, pokemon_id1, noisy_image2, pokemon_id2, result`.
  - **184,800 rows are labeled** (both ids given).
  - **79,200 rows are "unlabeled battles":** ids blank, result given.
  - `pokemon_id` is a **class index 1..1025, NOT a Pokédex number**. Class ids are a random permutation of the 1025 species. We recovered the mapping class → dex (`class_to_dex.npy`) by matching recognized silhouettes to PokéAPI sprites. You must rebuild this mapping yourself: fit templates of all dex species to labeled images and take the argmax per class. It's unambiguous except for look-alikes; resolve those by majority.
- **`test.csv` (80,000 rows):** two image paths per row, no ids, no result.
- **Images:** 32×32 grayscale PNGs. Pack them all into a uint8 array once (`(N,32,32)`), it's tiny.
- **Result definition:** result = 10 × wins / 1024 simulated battles, with **draws counted as half** (so values are multiples of 10/2048, but 91% are multiples of 10/1024).
  - Binomial **noise floor RMSE ≈ 0.077**.
  - ~34% of results are exactly 0 or 10.
  - The game is antisymmetric: M[a,b] + M[b,a] = 10. You can't test it in data because pairs never repeat or reverse, but build it into the model.
- **Image counts per class:** labeled train images exactly 157 per class; unlabeled train images exactly 67 per class. **Test is NOT class-balanced** (multinomial-like, per-class count sd ~12). Sinkhorn/count balancing of test posteriors HURT badly on public (75.44 vs 78.4). Do not balance test.
- **Image reuse:**
  - Train images can appear in several train battles.
  - **Test images appear in exactly one test battle and never in train.** So battle outcomes cannot inform test identities, but the other 79,999 test rows still constrain which pairs are plausible.

### 1.1 Structural constraints (very important)

- **Ordering:** in every labeled train row, `pokemon_id1 < pokemon_id2` (in class-id space). Assume the same holds for unlabeled battles and test. Test top-1 pairs satisfy it 99.58% of the time; the rest are recognition errors. So **only pairs with id1 < id2 are possible**, which cuts the pair space in half and fixes many errors.
- **No same-species battles.**
- **Uniqueness:** an unordered species pair appears **at most once across labeled train, unlabeled train and test.**
  - So any pair present in labeled train is impossible in test.
  - Pairs implied by confident pseudo-labels of the unlabeled battles are also (nearly) impossible in test.
  - Pairs implied by other test rows are also (nearly) impossible.
  - Caveat we discovered late: ~20 genuinely repeated pairs exist *within* the unlabeled-train battles. See §8 for how that misled our held validation.
- Per-class battle counts look like a random pair graph. No counting constraint beyond the above.

### 1.2 Leaks we checked and ruled out

Don't waste time on any of these:
- zip timestamps (uniform by class)
- zip order
- file size
- PNG metadata (only IHDR/IDAT/IEND)
- file names (not md5 of bytes)
- CSV row order
- per-species totals (consistent with random)

Test images never duplicate train images.

---

## 2. The images: where they come from and how they're corrupted

### 2.1 Source

The images are **silhouettes of PokéAPI sprites/artwork**. Data comes from the public `PokeAPI/sprites` GitHub repo plus the PokéAPI CSV tables (pokemon, stats, types, species, forms). We used it as external data and disclosed it in the course's supplement form. Do the same and check the rules/instructions for your course.

Silhouette = alpha channel > 0.5, cropped to the bbox, centered in a square, resized (LANCZOS) to 96 px, then rendered to 32×32 by the corruption model. Build a mask bank with **many variants per species**:

- `other/official-artwork` (current, plus older revisions of the artwork)
- `other/home` (and home female/shiny shapes are identical; female variants where the shape differs)
- **alternate forms** (Mega, Gmax, regional forms, palafin-hero, etc.)
- **Gen I/II game-version sprites:** red-blue, yellow, red-green JP, gold/silver/crystal; fronts and backs, species ≤ 251.
- **Ken Sugimori watercolor artwork** for Gen I/II: `other/official-artwork/versions/generation-i/red-and-green`, `red-and-blue` (151 each), `generation-ii/gold-and-silver`. This was a **major find**: it explained ~36% of Gen 1 images that no other source fit, and was worth roughly +1.5 public points.
- Sources checked and found **unused** (<0.5% of images): dream-world, showdown, BW animated/back/female, LGPE, X/Y, ORAS, USUM, SwSh, BDSP, PLA, crystal/emerald animated.
- Mirrored versions are produced by the flip in the generator; don't add them as variants.

Generator usage by kind (from truth fits): home ~44%, official-artwork ~43%, Sugimori/old-game ~9% (early gens only). Give variants a small **kind penalty** in nats (old game-version sprites +1–2 nats penalty). A learned per-kind usage prior did not help beyond this.

### 2.2 Corruption model

We fitted this to labeled images; parameter ranges come from fitting the true class to thousands of labeled images. The image is a silhouette (dark) on a lighter background.

- **Flip:** horizontal, 50%.
- **Rotation:** up to ±90°. The density falls from 0 to 90 (≈17%/10° near 0, ≈5%/10° near 90). About 1/6 of images are rotated more than 60°.
  - **Our first models used ±30/±60 and badly missed these.** Extending the template grid to ±90 took hard-image accuracy from 0.857 to 0.957.
- **Scale:** ~0.68–1.34 (1%/99%), plus anisotropy (small) and shear (most small, a mixture with ~8–22% of images having |shear| up to 0.15–0.30).
- **Shift:** up to ~±8 px (99%: 7.9).
- **Gaussian blur:** σ ~0.4–1.5 px (1%/99%: 0.41/1.19).
- **Levels:** background gray ~U(185,225); silhouette = background − contrast (~70–166); i.e. background ~168–230, fg ~45–135.
- **Gaussian pixel noise:** σ ~10–37.
- **Salt-and-pepper:** pixels set to **exactly 245 (salt) or 25 (pepper)**, total rate 0.1–2.8%. Exclude these exact values from likelihoods (treat as missing).
- **Random erasing:** 0–2 axis-aligned rectangles, sides 2–9 px, filled with background. First one with p ≈ 0.8–0.9; a second given the first with p ≈ 0.35–0.5.
- **Clipping:** at 0/255 (treat clipped pixels as censored).

**The parameters co-vary.** There are roughly three difficulty tiers, where noise, blur, low contrast and big rotation come together:

| Tier | Share | Rotation | Noise σ |
|---|---|---|---|
| Easy | 15% | ±30 | 10–17 |
| Medium | 35% | ±60 | 17–27 |
| Hard | 50% | ±90 | 26–37 |

When you build a synthetic generator, **sample whole parameter vectors jointly from fitted truth fits** (empirical joint), not independent marginals. Our calibrated synthetic images matched real ones closely:

| Statistic | Synthetic | Real |
|---|---|---|
| Background median | 172 | 168 |
| Foreground | 79 | 77 |
| Noise sd | 27.3 | 27.3 |
| S&P rate | 1.8% | 1.8% |
| Dark area | 0.291 | 0.297 |

### 2.3 What the image does NOT contain

The image carries **no class information beyond the binary silhouette shape**. We tested:
- interior intensity gradients (e.g. voltorb/electrode have opposite color halves)
- pixel classifiers on aligned residuals
- fitted fg/bg/σ/blur per class
- S&P/noise vs class

All were at chance. So identical silhouettes are truly indistinguishable:
- **finizen vs palafin-zero** default sprites are pixel-identical masks.
- **appletun vs flapple** are distinct except that both have the shared Gmax mask (images of both fit only that).
- **latias/latios** are identical only in their Mega forms.
- Near-identical blobs with IoU 0.92–0.97 include voltorb/electrode, solosis, munna and darmanitan.

For the true ties, use the **implied prior**. For finizen/palafin we split the pooled mass 50/50 when both template scores are within 1 nat; it gained 26 held SSE. A 64/36 split, from implied usage, is theoretically better but untested. Do NOT do the same split for appletun/flapple: our committee keeps real information there, and a forced split hurt by 33–49 SSE.

---

## 3. Recognition pipeline (where ~85% of the remaining error lives)

### 3.1 Stage A: a CNN committee (prior and candidate generator)

We started with a committee of off-the-shelf backbones fine-tuned on the 32×32 images (DINO, a tiny ViT, a CNN and SigLIP features), ~96.5% top-1. Then we added CIFAR-style ResNet/WRN models (ResNet18 w64/w96, WRN-16-8, WRN-28-10) trained on Kaggle T4/Colab GPUs. Lessons:

- **Train with pseudo-labels** of unlabeled train images and confident test images. Get them from belief propagation over battles (§4.3) and committee agreement: 148k test labels at 99.94% proxy accuracy, and unlabeled-train labels.
  - **Caveat:** a model trained on test pseudo-labels has **over-confident test posteriors** relative to held. Before pooling, **quantile-map its test top-1 probability onto its held distribution** (per-image temperature, ranks kept). Do this for any source whose held vs test top-1 confidence distributions differ (KS > 0.03).
- **±90° rotation augmentation and noise-matched augmentation are essential.** Error concentrates in low-SNR images: the lowest-SNR third holds 70% of errors.
- **The best CNN (t20):** WRN-28-10 trained on **half calibrated synthetic images** (rendered from the sprite masks with the joint corruption model, §2.2) and half real labeled images. 98.04% held top-1 alone. ~10 GPU hours on T4×2.
- **CNNs at 93–96% add nothing to a stronger pool.** A new source must be near the pool's level or complementary to help. Pool with a **log-linear pool** (`score = Σ w_s log p_s`, weights fitted by NLL on held pseudo-labels, classes missing from a source's top-32 get that source's min log-prob minus δ).
- **Store posteriors as top-32 sparse** (idx int16, prob float32). Never materialize dense 160000×1025 arrays.

### 3.2 Stage B: generative template likelihood (the big win)

For each image and each of its top-K candidate classes (K = 24–32 from the pool), fit every sprite variant of that class under the full corruption model and score by log-likelihood. This took us from ~97.4% to 99%+.

**Coarse search, for starts:**
- Exhaustive normalized cross-correlation at 16×16 (Gaussian profile likelihood with closed-form fg/bg) over:
  - flip
  - rotation −90..90 step 6
  - scale 0.65–1.4 (12 geometric steps)
  - shift ±6 px step 2
- Do this for every variant.
- Impute S&P pixels by a 3×3 median for this stage.
- Keep the best R starts per (image, class), with NMS so starts differ in flip/angle.
- R = 2–4 on CPU; on GPU we ran 16–32 starts.

**Refinement (gradient-based, 32×32, per start)** optimizes:
- full affine: rotation, scale, anisotropy, shear, shift (flip fixed)
- Gaussian blur σ
- fg and bg levels
- noise σ
- outlier fraction ε (Gaussian+uniform mixture)

Likelihood details that each gained:
- **S&P pixels** (exactly 25/245) excluded; **clipped pixels** (0/255) as censored.
- **Edge-jitter variance:** per-pixel variance σ² + (0.25·|∇μ|)², which absorbs sub-pixel misalignment at edges.
- **Random-erasing marginal inside the objective:** log Σ_rect p(rect) p(x | μ with rect filled by background), rect sides U{2..9}, p_e ≈ 0.9, p_e2 ≈ 0.5. Add it after ~1/3 of the steps (warm start without it). Avoid double counting the two-rectangle term; that bug collapsed the fit.
- **Soft priors on pose**, wide: the ±90 range, scale, blur. Plus an **extra post-hoc shear penalty** `200/2·shear²` (public +0.09), and **down-weight the template when fitted blur is large**: β_eff = β/(1 + 2·relu(blur − 0.9)). Template-only error is 7.5% at blur < 0.8 but 68% at blur > 1.2.
- **Final per-class score** = max over variants and starts of (ll + 1.2·erase_gain − variant_kind_penalty − pose_penalties).
- **Deep search:** for candidate pairs within ~20 nats of the image's best, add 8 jittered restarts plus the top-24 coarse starts over all variants on GPU. **Accept a deep-search improvement only beyond a 10-nat margin** (`s = s_basic + relu(s_deep − s_basic − 10)`). Using raw maxima of more starts inflated wrong classes and hurt.
- **Antialiased rendering** gave +40 nats on clean images but no held gain.

**Turning scores into a posterior source:**
- template log-prob = β · clip(score − max_score, −clip, 0), with β ≈ 0.5 and clip ≈ 7 (both tuned on held).
- Pool log-linearly with the committee.

**GPU port:** we ported the fitter to PyTorch (batched `affine_grid`/`grid_sample` rendering plus separable Gaussian blur) and ran it on Kaggle's free 2×T4. That's ~1M fits per hour. A CPU-exact replica check is worth doing.

### 3.3 Stage C: learned candidate re-ranker (conditional logit)

For images with template fits:
- take the pooled top-K (**K = 24 was best**; 8 was worse, 32 slightly worse)
- build per-candidate features
- fit a softmax over the K candidates, with the pooled log-prob as an offset with a free coefficient and L2 0.003

Features:
- pooled, committee and template-source log-probs and ranks
- template score gap to the best class, and its rank
- best-fit pose: |angle|, blur, scale, shear, aniso, ε, σ, erase gain, with hinge features at search limits (|ang| > 75, blur > 1.5, scale < 0.7 / > 1.35) and gap×pose interactions
- silhouette IoU with the template-top and pooled-top classes
- **committee-member features:** mean/std/min of the member log-probs, top-1 vote share
- **residual features at the fitted pose** (render the mask, least-squares fg/bg, 3×3-median normalized image):
  - extra = dark mass outside the mask
  - miss = missing body mass
  - missb = miss minus the best 2–9 px box (i.e. not explained by erasure)
- **pose log-prior:** independent 1-D KDEs of each pose parameter from labeled truth fits
- **dense refit features:** for uncertain images (p1 < 0.995), a GPU refit of the top-16 candidates with more starts; gap-change features
- **synthetic-trained WRN CNN** features: log-prob, is-top-1, log-rank

Training targets are held images (unlabeled train images that appear in held battles) with confident pseudo truth (conf > 0.75 weighting).
- **Cross-fit over 5 folds of battle-graph connected components**, so no image is scored by a model that saw it or any image it battled.
- Average over 20 fold seeds.
- Test uses the all-held model.
- Combine new feature models by **"hybrid" replacement**: the new model sets only the top-m classes' probabilities (m = 1 or 2) and the base model's shape is kept for the rest. This was much safer than replacing the full posterior.

Gains, in held SSE units where one flipped row ≈ 25–50 SSE:

| Change | dSSE |
|---|---|
| Base re-ranker | −65 |
| K=24 + member features | −181 |
| Residuals | −22 |
| Pose prior | −30 |
| Dense refit | −44 to −139 |
| Synthetic CNN | −32 |

Final recognition: **99.17% top-1 on held** (179 wrong of 21,497 held images); test expected ~99.15%. Calibration is good: observed MSE ≈ posterior variance.

---

## 4. Matchup model (the 1025×1025 matrix M)

### 4.1 Architecture (`hyb` family)

**An antisymmetric MLP:** logit(M[i,j]/10) = f(i,j) − f(j,i). This guarantees M + Mᵀ = 10.

**Per-species input:**
- learned embedding (D = 64–128) plus real PokéAPI base stats and types (via class→dex)
- the hidden 5-class one-hot (§4.4)

**Pair features:**
- type effectiveness, both directions
- damage-race features: log damage fraction per turn, log turns-to-KO
- one-hot of the hidden-class difference d = (h_b − h_a) mod 5
- logit of a fitted simulator's prediction (§4.5)

**Training:**
- 2-layer MLP H = 384–512, dropout 0.1
- BCE loss on y/10
- AdamW lr 6e-3, wd 1e-4, grad clip 1
- 120 epochs, batch 2048
- embedding L2 1e-3

The production config was D128 H512 drop0.1 ep120 lr 6e-3 clip 1, plus the hidden-class one-hot, the sim features and the sim-matrix feature.

**Data:** labeled battles plus **pseudo-labeled unlabeled battles** (hard top-1 labels where both images have conf > 0.99, weight 1; ~71k extra rows). Pseudo rows took true-ID val RMSE from 0.212 to 0.184 early on; by the end they were worth only ~10 SSE.

**Seed-average:** 5 seeds gave −65 SSE vs 1 seed; 10 seeds another −3. Seed averaging saturates around 10.

**Blending two different architectures (50/50)** gave a small consistent gain early on.

Matrix quality: true-ID val RMSE went from 0.128 (plain), to 0.1196 (wider), to 0.108 (hidden factor), to 0.1058 (+ sim features), to **0.1010** (+ fitted simulator matrix feature). Seed ensembles reached ~0.097.

### 4.2 Things that did NOT help the matrix

- low-rank bilinear terms
- 3 layers
- MSE loss
- full 18-dim effectiveness vectors as features (hurt)
- movesets and abilities from PokéAPI (the simulator doesn't use them)
- per-species simulator params as features (leak, overfit)
- out-of-fold per-species sim
- EM-style soft pseudo battles (much worse)
- v3 hard labels in place of the original pseudo labels (worse on held)
- logit temperature calibration
- wider/longer models beyond D128 H512 ep120
- dropping the ~0.14% inconsistent pseudo battles

### 4.3 Pseudo-labels for unlabeled battles (belief propagation)

Each unlabeled battle gives a likelihood over (species_a, species_b) through N(result; M[a,b], σ), made robust: **Gaussian+uniform mixture**, σ 0.15–0.4, ε 0.02. Images appear in several battles, so run **loopy belief propagation** over the image–battle graph:
- prior = pooled image posterior at temperature 2
- cavity messages, damping, several rounds

The result is near-certain labels (median top-1 0.999999) that agree 99.9% with the committee where the committee is confident.

**Use a held-clean matrix and drop held rows ("noheld" mode) when building labels you'll evaluate on held.**

### 4.4 Hidden 5-class cyclic factor (major discovery)

Take an SVD of logit(M):
- The first pair of near-equal singular values is **strength** (r = 0.92 with base-stat total).
- The **second near-equal pair (SV ~0.95 of the first) correlates with no PokéAPI attribute**. In that plane the species' angles fall into **5 tight clusters 72° apart, exactly 205 species each**: a random rock-paper-scissors-lizard-spock label h ∈ {0..4}.

With d = (h_b − h_a) mod 5:
- d ∈ {1,2}: side a wins (mean y 0.77); in the simulator, side a's damage is ×1.6.
- d ∈ {3,4}: side a loses (0.23), damage ÷1.6.
- d = 0: neutral (0.50).

Proof case: charmander and cyndaquil have identical stats and types but correlate only 0.18 on common opponents. They differ exactly in this label.

Recover the labels by **SVD init, then coordinate ascent of simulator winner-accuracy on labeled rows** (stable after one change). Adding this factor raised a stats/types duel simulator from 76% to **97.1% winner accuracy**, and the matrix from 0.1196 to 0.108 val.

### 4.5 Reverse-engineered battle simulator (feature for the matrix)

The structural simulator with no per-species parameters (99% winner accuracy, RMSE 0.46 on the 0–10 scale) is a **KO race**:

- **Stats:** level 100, IV 31: stat = 2·Base + 40 (approximately), HP = 0.95·2·Base + 142.
- **Damage per hit:** (42·P·A/D/50 + 1.6) × STAB 1.60 × type-chart multiplier × hidden multiplier (×1.6 or ÷1.6).
  - P ≈ 29 (per attack type 28.5–31).
  - Each side uses the best of its own types × {physical (Atk/Def), special (SpA/SpD)} plus a **typeless backup move** at 0.68·P (best category).
  - The standard type chart; immunity is effectively 0.
- **Per-hit random multiplier X:** ~23–27% zero-damage hits (miss-like); the rest broad, 0.55–1.7, mean ~1.0.
- **Turn order:** first mover P = sigmoid(20·log(speed_a/speed_b)).
- **Win probability:** the exact KO race (cumulative damage ≥ HP). Compute it via FFT convolution of the per-hit pmf.

Fit the constants by differentiable (PyTorch) maximum likelihood on labeled rows. Use logit(sim M) as a pair feature in the MLP. That took val from 0.1058 to 0.1010 and gave **public +0.014** (tmpl22 → tmpl23).

Per-species stat offsets push the sim to 0.24 RMSE, but as a feature they leak and hurt. Movesets, random IVs/EVs/natures, random move choice and ATB speed systems were all worse. The remaining residual (logit sd ~0.3) has no structure we could find.

---

## 5. Prediction: expected matchup under pair posteriors with soft exclusion

For each row with image posteriors p₁ (top-k₁) and p₂ (top-k₂), using ks = 8 candidates per image:

```
pred = Σ_{i,j} p1(i) p2(j) W[i,j] M[i,j] / Σ_{i,j} p1(i) p2(j) W[i,j]
W[i,j] = base[i,j] · exp(log-exclusion[i,j])
base[i,j] = 1 if i < j (class ids) and (i,j) is not a labeled-train pair, else 0
log-exclusion[i,j] = a_u · Σ_{unlabeled battles r} log(1 − P_r(i,j))      # pseudo beliefs (top-8 each side)
                   + α_s · Σ_{other rows r in the same set} log(1 − P_r(i,j))  # own row divided back out
```

- P_r(i,j) = the pair posterior of battle r: the product of its two images' beliefs, symmetrised over the unordered pair.
- Only (1025×1025) accumulators and small (n,k,k) arrays are needed.
- **α_s (in-set weight) = 1.0 for tmpl25.** α_s = 0.8 looked better on held (−12.8 SSE, both halves) but is **untested on public**.
- **Iterating the in-set term (mean-field) hurts**, at 2–5 iterations, damped or not.
- **Pair-exclusion was worth about +1 public point** when introduced (78.42 → 79.39), and the test-row exclusion a little more.
- **Temperature.** In the early (weaker-model) era, test wanted a higher posterior temperature than held. That was a symptom of over-confident sources. Fix it with the quantile mapping (§3.1), then tune T and α_s on held **with the 80k test rows added as extra exclusion rows**, so the held environment has the same exclusion pressure as test. With good calibration, T = 1.0.
- Things that didn't help:
  - per-row temperatures (overfit)
  - shrinking uncertain rows toward a smoother target (fitted weight ≈ 0)
  - sharpening
  - confidence-based tempering

---

## 6. Validation protocol (critical; this is how we avoided fooling ourselves)

- **Held set:** **12,000 unlabeled-train battles**, whose results are known but which are excluded from everything trained on battle results (matrix, pseudo-label BP). Their images (21,497) get pseudo-truth from BP over the *non-held* battles plus image evidence.
- **Two halves:** split the held battles into two halves and **require improvement on BOTH halves** before accepting any change. Held SSE is dominated by a few rows (one flipped row ≈ ±25–50 SSE), so the headline number is noisy. Report dSSE per half; for re-rankers, use 20 bagged fold seeds.
- **Held-clean twins:** every test artifact (matrix, pseudo labels, re-ranker) has a held-clean twin trained without the held battles. Use the twin for held evaluation and the "all" version for test.
- **Held → public mapping:** ~0.046 held RMSE per public point now. Earlier it was 0.01 held ≈ 0.26 public. Expect public gains smaller than held suggests when the gain comes from a handful of rows.
- **Labeled val split** (15,000 labeled rows) for matrix-only experiments (true-ID RMSE).
- **Oracles** tell you where to work. At the end:

| Scenario | Held RMSE |
|---|---|
| Current system | 0.4358 |
| Perfect IDs + current M | 0.241 |
| Current IDs + perfect M | 0.4176 |

So recognition still dominates.

**Error decomposition at the end:**

| Row type | Share of rows | Share of SSE |
|---|---|---|
| Both images right | 98.3% | 16% |
| One image wrong | 1.66% | 73% |
| Both images wrong | 0.03% | 10% |

---

## 7. Score history (what each step was worth publicly)

| Public | Change |
|---|---|
| 76.4 → 78.42 | committee + hyb matrix (embeddings + stats/types + antisymmetric MLP) |
| 79.39 | pair exclusion from labeled and pseudo-labeled pairs |
| 80.3 – 81.1 | soft exclusion, CNN pooling, temperature fixes |
| 81.5 – 82.5 | log-linear pool, better matrix, quantile mapping, v3 BP pseudo-labels |
| 82.2 → 84.7 | generative template recognizer (±60, then ±90 rotations) |
| 85.1 → 86.1 | erasure model, edge jitter, blur weighting, shear prior |
| 86.54 | old Gen I/II game-sprite variants |
| 88.06 | Sugimori watercolor artwork variants |
| 88.61 | GPU K32 template search with all variants |
| ~89–90.4 | deep search with margin, tie split, re-ranker, residuals, pose prior, dense refit |
| 90.45 | synthetic-trained WRN CNN feature (tmpl20) |
| 90.47 | blended matrix architectures (tmpl21) |
| 90.52 | hidden 5-class factor (tmpl22) |
| 90.537 | fitted-simulator feature in the matrix (tmpl23) |
| **90.544** | 10-seed matrix (tmpl25), **best** |
| 90.427 / 90.446 | unlabeled-exclusion floor (tmpl29/tmpl30); held looked better, public worse (see §8) |

---

## 8. Traps and lessons (read these twice)

1. **Held validation can be structurally biased.** Our held rows are unlabeled-train battles. ~20 species pairs genuinely repeat *within* unlabeled train, but test apparently never repeats pairs with train.
   - So capping the unlabeled-exclusion log-weight at −4 looked great on held (−56 SSE on both halves) and **lost 0.12 public points**.
   - For anything touching the uniqueness constraint, held is not trustworthy; the full-strength exclusion is right for test.
2. **Better identity accuracy/NLL ≠ lower battle SSE.** Several attempts improved truth NLL or top-1 and raised held SSE:
   - a verification CNN
   - a learned template scorer
   - pair-specialist CNNs trained on synthetic data
   - wider dense search

   SSE depends on *where wrong probability mass lands* through the pair mask, not just on accuracy. Always evaluate end-to-end SSE.
3. **Specialists for near-identical pairs don't help.** A calibrated synthetic specialist did recover some real signal (voltorb/electrode 66%, flapple/appletun 76% on random labeled images). But on the hard held images the existing posteriors are already better, and every blend hurt.
4. **Over-confident sources break transfer.** Anything trained on test pseudo-labels needs its test confidence quantile-mapped to held before pooling.
5. **Don't balance test classes.**
6. **More starts or a wider search can hurt:** accept deep-search improvements only beyond a margin.
7. **Never load dense 160000×1025 arrays.** Use top-32 sparse everywhere; the whole pipeline then runs in a few hundred MB.
8. **Kaggle GPU kernels:**
   - Kaggle drops dataset subfolders; upload flat files.
   - Wait until a new dataset version actually lists its files before pushing a kernel that reads it.
   - 2 concurrent GPU sessions, ~30 GPU h per week.
   - On 2×T4, CNN training can be CPU-bound (data generation). Generate synthetic data on the GPU.
9. **Pseudo-labels from BP are nearly perfect** (~0.1% wrong). Softening them doesn't help, except for the duplicate-pair issue above.
10. **Search coverage is not the bottleneck:** of 99 confidently wrong held images, 96 had the true class fitted densely and still lost. The remaining errors are genuine look-alikes under heavy noise.

---

## 9. Suggested build order for you

1. Pack images; parse CSVs; set up the held protocol (12k unlabeled battles, two halves, held-clean twins). Write the end-to-end held scorer first.
2. Download PokéAPI CSVs and the sprites repo (sparse checkout of the needed folders). Build silhouette masks for all variants (§2.1). Recover class → dex.
3. Baseline recognizer: a CNN (WRN) trained on real labeled images plus calibrated synthetic renders, with ±90° rotation and the full corruption model. Store top-32 posteriors.
4. Matrix v1: antisymmetric MLP with embeddings and stats/types, trained on labeled battles. Check true-ID val RMSE (~0.12–0.13).
5. Prediction with pair exclusion (ordering, labeled pairs, in-set test rows). Submit to anchor the held → public mapping.
6. Belief-propagation pseudo-labels for unlabeled battles; add them to matrix training and to exclusion.
7. Template fitter (coarse NCC ±90 + gradient refine with S&P exclusion, censoring, edge jitter, erasure marginal, priors). GPU port. Pool with the CNN.
8. Hidden 5-class factor via SVD; simulator fit; matrix v2 with both; 5–10 seeds.
9. Candidate re-ranker with template, pose, residual and committee features, cross-fitted over battle-graph components.
10. Tie handling for identical silhouettes; final tuning on held (both halves), then submit.

Ideas we did not finish that may still pay off:
- an implied-prior split for finizen/palafin (64/36 instead of 50/50)
- α_s = 0.8 on public
- a genuinely different matrix model family for ensemble diversity
- anything that extracts real signal for voltorb/electrode and flapple/appletun *on the hard images specifically*

Good luck. Measure everything end-to-end, insist on both halves, and be suspicious of gains that come from a handful of rows.
