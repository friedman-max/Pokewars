# Recognition research: getting from 97.4% to 99.7% top-1

This plan covers 32x32 grayscale Pokémon silhouettes with heavy corruption, 1025 classes, Kaggle T4x2, and about 30 GPU-h per week. It was written 2026-11-19. Citations are arXiv IDs; numbers marked "~" are from memory of the papers, not re-checked.

## 0. Framing: what 99.7% requires

- Going from 97.4% to 99.7% means cutting the error **8.7x** (2.6% to 0.3%). Regularization tweaks on the current recipe usually give 10–30% relative error reduction each, so they cannot get there alone. The plan has to change one of three things: the **data regime** (effectively infinite, correctly distributed samples), the **model capacity and schedule** (much larger and longer), or the **inference** (likelihood re-ranking and TTA on the hard tail).
- The errors are concentrated: 7.4% in the noisiest decile vs 0.3% in the cleanest. Roughly 70% of all errors come from the 2–3 noisiest deciles. Every technique below should be judged on **error in the noisiest 20%**, not on overall accuracy. Track per-decile error on a fixed held split for every run.
- **Check the Bayes limit before spending GPU-hours** (about 1 CPU-hour). Some Pokémon pairs have near-identical silhouettes (forms, evolution lines, mirrored pairs once you allow flips). At sigma ≈ 36/255 with 2–3% impulse noise, some images in the noisiest decile may be genuinely ambiguous. If an oracle with clean templates (Section 1, item 1) still makes more than ~0.3% total error, 99.7% top-1 is unreachable from pixels alone. The remaining errors then have to be resolved by the battle-result side information through the joint decoding you already do. Knowing this early decides whether to invest in pixels or in joint inference.

## 1. Ranked techniques (by expected gain per GPU-hour)

### 1. Recover a clean template per class, then (a) train on unlimited synthetic data and (b) re-rank the top-k by template likelihood
- **Why.** If each class is one fixed sprite and all variation comes from the known corruption pipeline (affine, crop, contrast, Gaussian noise, salt/pepper), then the Bayes-optimal classifier is a likelihood over (class, pose). A CNN trained on unlimited fresh samples from that exact generator approaches it. With 157 real images per class, overfitting to the specific noise draws is the main gap to Bayes. Fresh noise every step removes it: this is the "infinite data" regime, where long schedules keep improving.
- **How to get templates without external data.**
  1. Take the roughly 370 pseudo-labelled images per class (labelled train, pseudo-labelled train, and test).
  2. Use the highest-SNR 30–50% of them.
  3. Align each to a reference by grid search over flip, rotation, scale and shift. Alternatively, align by congealing or a small spatial transformer.
  4. Average the aligned images, which cuts noise by about √N, then threshold or soft-threshold.
  5. Iterate 2–3 times.
  This runs on CPU or GPU in under 1 h. First check that it is legal: are clean sprites external data? Templates estimated from the competition's own images are safe.
- **Verify the generator.** Fit the corruption parameter distributions from data: the sigma histogram, impulse rates, and the affine ranges, which can be read off the alignment step. Then confirm that a frozen model's confidence and accuracy on synthetic held-out images matches real held-out images, per SNR decile.
- **(a) Train.** Train WRN-28-10 or ResNet18 on a mix of about 50% synthetic and 50% real/pseudo-labelled images (the real half guards against generator mismatch). Generate images on the GPU (`F.grid_sample` + noise), which costs nearly nothing per batch. **Oversample high-noise draws**, e.g. sample sigma from the upper half of the range 2x as often.
- **(b) Re-rank.** For the top-5 classes from the ensemble, compute the max (or sum) over a pose grid of log p(x | template, pose) under a robust Gaussian+impulse likelihood. Combine it with the ensemble logits; fit the weight on held. This is cheap because there are only 5 candidates, about 2k poses, and 1024 pixels per image. Apply it only to the low-SNR or low-margin 20% of images.
- **Expected gain.** This is the one item with a plausible path to an error reduction of several times, mostly in the noisy tail, because it attacks the actual cause of the errors (too few noise realizations per class). If templates are not unique per class (e.g. sprite variants), use 2–4 templates per class via k-means.
- **Cost.** About 1 h of template work, then about 4–6 GPU-h of training; re-ranking takes under 0.5 GPU-h.
- **Risks.** Mismatch between the generator and the real corruption: wrong contrast model, crop handling, or interpolation kernel. Mitigate with the synthetic-vs-real calibration check and the real-data half of each batch.
- **Evidence.** Training on randomized simulated data matches or beats real data when the simulator covers the true distribution (domain randomization, Tobin et al. 1703.06907). Matched-noise training is close to optimal for Gaussian corruption (Rusak et al. 2001.06057, "A simple way to make neural networks robust against diverse image corruptions": Gaussian-noise augmentation alone gives large gains on ImageNet-C noise categories). Analysis-by-synthesis is near-Bayes for few-template recognition (e.g. Schott et al. 1805.09190 on MNIST).

### 2. Distill the ensemble into one large, long-trained student on all ~380k images (Noisy Student / "patient and consistent" KD)
- **What.**
  - **Teacher:** your 97.4% pooled ensemble plus TTA. Produce soft targets for every image: labelled train, all unlabeled train, and **all 160k test** images (transductive training is legitimate here).
  - **Student:** WRN-28-10, or PyramidNet-110 (alpha 270) with ShakeDrop if throughput allows.
  - **Loss:** KL to the teacher at T = 1–2, plus CE on hard labels where available.
  - **Function matching:** compute the teacher on the *same* augmented and mixed-up view the student sees (consistent), using a cached teacher plus a cheap online student-ensemble EMA, and train for many epochs (patient).
  - Add **stochastic depth/dropout and strong augmentation on the student only** (Noisy Student), keep EMA weights, and iterate once: the student becomes the next teacher.
- **Expected gain.** Noisy Student gave a large ImageNet gain (Xie et al. 1911.04252), and patient, consistent KD lets a student match or beat its teacher with long schedules (Beyer et al. 2106.05237). Here, expect a single model at or slightly above ensemble accuracy, about 97.5–98.2%. The student then adds diversity to the next ensemble.
- **Cost.** A cached-teacher variant needs no teacher forward passes. WRN-28-10 at 32x32 fp16 on T4x2 runs roughly 380k images in about 4–5 min per epoch, so 100 epochs take about 7–8 h, i.e. one Kaggle run.
- **Risks.** Label smoothing in the teacher hurts distillation (Müller et al. 1906.02629), so produce the soft targets from non-smoothed or temperature-calibrated models. Confirmation bias on the noisy tail: keep soft targets there (do not threshold them) and let item 1's synthetic data supply true labels for hard noise draws.

### 3. Corruption-aware input pipeline: impulse masking, robust contrast normalization, noise-level channel
- **What.**
  - Detect salt and pepper (pixels at exactly 255 or 0 that disagree with their 3x3 median by a margin). Replace them with the local median and pass a **binary mask channel**.
  - Normalize contrast per image robustly: median and MAD, or the 5th/95th percentiles computed with impulses excluded.
  - Estimate sigma per image (the MAD of a Laplacian or wavelet high band on non-impulse pixels). Feed it as a **constant noise-level map channel**, as FFDNet does (Zhang et al. 1710.04026), or through FiLM conditioning.
  - Inputs become 3 channels: cleaned image, impulse mask, sigma map. This is a drop-in change for CIFAR-style nets.
- **Expected gain.** About 10–25% relative error reduction concentrated in the noisy decile. Impulse noise is a large distortion per pixel at 32x32, and an explicit mask removes it nearly for free. The sigma channel also improves calibration, which helps the downstream pooling and the battle-matrix stage.
- **Cost.** Essentially zero GPU. Validate as a 2–3 GPU-h ablation on ResNet18.
- **Risks.** Gaussian-noise clipping also produces 0/255 pixels. Use the median-disagreement test, not equality alone. A full learned denoiser front-end (DnCNN, 1608.03981) or feature denoising (Xie et al. 1812.03411) is **not** recommended first: end-to-end classifiers already learn denoising, and a separate denoiser adds cost and hallucination risk on 32x32 shapes.

### 4. Test-time augmentation over the group, not over noise; then a diverse ensemble
- **What.**
  - Average logits over the transformations the generator applies and the model is invariant to: hflip (x2), vflip if the generator uses it, ±10–15° rotations, ±1–2 px shifts, and 0.9/1.1 scales. That gives 8–16 views.
  - Learn the per-view weights on held (Shanmugam et al. 2011.11156 show that learned aggregation beats a uniform mean).
  - **Do not rely on "add more noise and average".** Extra noise only destroys information. It acts like randomized smoothing (Cohen et al. 1902.02918), which helps certified robustness, not clean-distribution accuracy. Mild median-filtered or impulse-cleaned views are fine as additional views.
- **Expected gain.** Typically +0.2–0.6 points absolute at this accuracy level, more on low-SNR images. Ensembling 3–5 diverse members (scratch CNN, distilled student, fine-tuned pretrained model, synthetic-trained model) on top adds a similar amount. The views to keep are the ones whose errors are least correlated.
- **Cost.** Inference only: 16 views x 230k images on WRN-16-8 takes under 15 min.
- **Risks.** Rotated or scaled views introduce interpolation artifacts at 32x32. Use views that the training distribution already contains.

### 5. Fine-tune one pretrained backbone end-to-end at upsampled resolution (as a diverse ensemble member)
- **What.**
  - Upload ImageNet weights as a Kaggle dataset: ConvNeXt-T (2201.03545), ResNet-50 (timm a1), or EfficientNetV2-S.
  - Upsample 32 to **128** with bicubic interpolation, which is about 4x cheaper than 224. Repeat grayscale to 3 channels.
  - Fine-tune all layers with AdamW at a low LR (layer-wise decay about 0.7) for 10–20 epochs on all pseudo-labelled data, with on-the-fly corruption augmentation plus mixup.
  - FixRes (1906.06423): train at 112 and test at 128–144 for a small free gain.
- **Expected gain.** Frozen linear heads on DINO/SigLIP (96.5%) underuse these models, because full fine-tuning typically closes most of the gap to scratch-trained SOTA on small images. BiT-L reaches ~99.4% on CIFAR-10 and ~93.5% on CIFAR-100 at upsampled resolution (Kolesnikov et al. 1912.11370), and pretraining improves corruption robustness (Hendrycks et al. 1901.09960). Here, expect a single model of about 97–98%, most valuable for its **error diversity** in the ensemble.
- **Cost.** About 4–6 GPU-h. Throughput is roughly 4x lower than WRN at 32px.
- **Risks.** Domain gap: grayscale silhouettes vs natural images. 224px is not worth it on T4. ViT/DeiT from scratch on 32x32 is poor without very long schedules (Lee et al. 2112.13492); fine-tuned ViT at 128+ is OK but slower than ConvNeXt.

### Lower priority (less gain per GPU-hour)

| Technique | Verdict |
|---|---|
| FixMatch / FlexMatch (2001.07685 / 2110.08263) | Low marginal value: ~98% of unlabeled train and ~93% of test already carry 99.9%-accurate labels. The remaining ~7% of test is exactly the noisy tail, where weak-to-strong confidence thresholds rarely fire. Item 2 (soft-target distillation) covers that tail better. Optional: a consistency loss **across two independent extra-noise draws** of the same image, which is cheap and acts as a robustness regularizer. |
| Meta Pseudo Labels (2003.10580) | Expensive (teacher+student updates per step) for little gain over Noisy Student at this label quality. Skip. |
| SAM / ASAM (2010.01412 / 2102.11600) | ~1–2 points lower CIFAR-100 error for WRN-28-10, and robust to label noise. It **doubles step cost**, though, so in a fixed 12 h budget a 2x longer plain SGD run with EMA/SWA (1803.05407) is often equal. Use it only on the final student if time allows, or use LookSAM/ESAM variants. |
| CutMix (1905.04899) | Pastes mismatched silhouette fragments. On a shape-identity task it can hurt fine distinctions, so prefer mixup at low alpha (0.2) or none in distillation. Run a quick 2 h ablation only if you have spare time. |
| Architecture swaps | For 32x32: WRN-28-10 is the best capacity/throughput point on T4. PyramidNet+ShakeDrop is best on CIFAR-100 (~10–11% error with SAM) but about 3x slower. ResNeXt adds nothing over WRN at equal FLOPs. A ConvNeXt adaptation needs a stem without stride-4 patchify (use 3x3 stride 1), which is untested and risky. |
| Longer schedules | Help a lot **only if the data is effectively infinite** (item 1) or the target is soft and consistent (item 2). On the current 161k fixed images, 200+ epochs mostly overfit the noise draws. |

## 2. Top-5 plan for the next 2–3 Kaggle runs

**Pre-run CPU work, ~half a day, no GPU.**
- Estimate templates by aligned averaging of high-SNR images.
- Run the Bayes-limit check: template-likelihood classification of held images given true poses, then with pose search.
- Fit the corruption-parameter distributions.
- Build the impulse-mask, contrast and sigma preprocessing.
- Cache the ensemble's TTA soft targets for all ~390k images.

**Run 1 (12 h, both GPUs, in parallel).**
- **GPU0:** ResNet18 or WRN-16-8 ablation, 3-channel preprocessing (item 3) vs baseline, 3 h each.
- **GPU1:** WRN-28-10 trained on 50% synthetic + 50% real/pseudo-labelled images with high-noise oversampling (item 1a), about 8 h.
- **Report:** per-SNR-decile error on held and the synthetic-vs-real calibration gap.

**Run 2 (12 h).**
- **GPU0:** distillation student (item 2), WRN-28-10, with item 3's inputs, the item 1a synthetic stream, and teacher soft targets on all train+test. Use EMA and 100+ epochs.
- **GPU1:** ConvNeXt-T fine-tune at 112–128 px (item 5), about 6 h. Then run group TTA inference for all members (item 4).

**Run 3 (optional, ~6 h).**
- Second Noisy Student iteration, with the Run 2 ensemble as teacher.
- Template top-5 re-ranking on the low-margin 20% (item 1b).
- Final pooled ensemble with learned TTA weights.
- Re-fit the downstream temperature and quantile maps (`tgap`). Models trained on test pseudo-labels will again be over-confident on test, so apply the same transfer rule.

**Ranking summary (expected gain per GPU-h).**
1. Templates + synthetic data + likelihood re-ranking: largest upside; the only path to an 8x error cut.
2. Ensemble distillation / Noisy Student on all images.
3. Impulse mask, contrast and noise-level input channels: nearly free.
4. Group TTA plus a diverse ensemble: inference-only.
5. Pretrained ConvNeXt/ResNet fine-tune at 128 px: diversity member.

**Realistic expectations.** Items 2–5 together plausibly reach about 98.3–98.8%. Reaching ≥99.7% likely needs item 1 to work, *and* the Bayes check to show that the noisiest decile is not intrinsically ambiguous. Otherwise, the remainder must come from battle side information in joint decoding.
