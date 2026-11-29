# Working status (handoff)

## t20 (2026-11-28/29): synthetic-data CNN; tmpl20 built, NOT submitted
- Calibrated generator (src/t20_genparams.py -> kaggle/synth_ds/gen.npz; template a2 forward model on GPU) + WRN-28-10 / WRN-16-10 trained half synthetic, half real (kaggle/cnn20, ~10.2 GPU h; round 2 kaggle/cnn20c ~11 GPU h). Held top-1: cnn20e 98.04%, cnn21e 98.08% (committee 97.73%, tmpl19a 99.45%); right on 24-28 of the 115 tmpl19a-wrong held images.
- Re-ranker (src/t20_rerank.py, feature `cnn:<tag>:lp+top+rk`): tmpl20 = config B with cnn20e, held 0.4422 (0.4462/0.4383), dSSE -32.1 (+16.3/-48.4) vs tmpl19a, dNLL -0.0002, fixed 5 / broken 3; 164 test top-1 changes. Build: see out/t20/build_tmpl20.log (cfg out/t20/s1.json[1], Ts [1.0]).
- cnn21e in its place: +32.7 (+65.1/-32.4); cnn20e+21e +33.4. Rejected.
- Dense refit widening not run: 104/108 tmpl19a-wrong in-scope held images already have the truth dense-fitted; the rest are silhouette ties. Realistic ceiling about 90.5-90.7.

## t19 widened dense refit (2026-11-24): tmpl19 / tmpl19a = hyb [tmpl18, widened dense features, m1 / m2]; held 0.4476 / 0.4453, dSSE vs tmpl18d -113 / -139, NLL 0.0233 -> 0.0219 / 0.0215. NOT submitted
- Dense refit widened (`src/t19_data.py --p1 0.995 --K 16`): images with tmpl12 OR tmpl18d p1 < 0.995 (held 655 -> 1193, test 4401 -> 8519), candidates = union of tmpl12 / tmpl18d top-16 minus the pairs already in out/tgpu/t14_dense (new pairs held 16.8k, test 124k). Kaggle job dense2:{held,test}:p2:R16:N16:P3 (kernel version 8, `bash out/t19/pipe_dense2.sh`): 0.44M + 3.24M fits, 1549 s + 11383 s on 2 x T4 (~3.7 h GPU) -> out/tgpu/t19_dense2. Held wrong images (tmpl18d, conf > 0.99 truth): 115 in template scope, truth in tmpl12/tmpl18 top-8 97, top-16 111, so K16 is where the extra coverage is.
- `src/t19_rerank.py prior` merges old + new dense fits -> out/t19/prior_dense2_{held,test}.pkl; feature set `pdense2:<cols>` = t18 pdense columns from the merged fits. Screens (20 fold seeds, out/t19/screen{1..4}.log, deltas vs tmpl18d at the same T):
  - **tmpl19 = hyb [tmpl18, pdense2 dgpm+dim+dh+dmt l2 0.002, m1]**: T0.9 0.4487 -115.3 (-106.6/-8.7); **T1.0 0.4476 (0.4538/0.4414) -113.2 (-103.1/-10.1), dNLL -0.0014, 10 fixed / 2 broken**; T1.1 0.4471 -112.0 (-100.6/-11.4); fold seed 100 -119.0 (-104.4/-14.6). l2 0.003: -112.0 (-104.4/-7.6), 10/4.
  - **tmpl19a = same at l2 0.003 with m2 (dense model sets the top-2)**: T0.9 0.4465 -139.1 (-165.3/+26.1); **T1.0 0.4453 (0.4431/0.4474) -138.7 (-160.5/+21.8), dNLL -0.0018, 12 fixed / 5 broken**; T1.1 0.4447 -138.3 (-156.1/+17.8); seed 100 -150.6 (-164.8/+14.2). Half 2 worse, like tmpl18d. l2 0.002 m2 -122.9 (+33 half 2), 11/7.
  - Old dense (t14 scope) with m2/m3: +56 / +75 (rejected).
- Matrix refresh (direction 2), NEGATIVE: BP pseudo-labels with tmpl18d as the held-image prior (`t13_pseudo.py --hprob tmpl18d --hT 1 --lik mix --sigma 0.15 --T 2.0`, out/t19/ps/h18d_*.npz); pseudo_cc with the held images replaced (out/t19/ps/cc18d_*.npz: held conf > 0.99 19943 -> 21227, 88 labels changed). 6-seed held-clean hyb2 (`out/t19/mat.sh`, out/t19/nh_ens_M.npy) with tmpl18d posteriors (`src/t19_mat.py`): 0.4602 vs old 6-seed 0.4577 (dSSE +27.2: +1.6/+25.6); the 3-seed version +37.9. Using the new labels for the held pair mask (lu) is also worse (+27.5). The test-side twin out/t19/all_ens_M.npy exists but is NOT used.
- Build: `bash out/t19/finish.sh` (CPU ~10 min after the GPU job) -> probs/tmpl19{,a}_{unl,test}_top32.npz, submissions/tgap_tmpl19{,a}.csv (80000 rows, row_ids checked against tmpl18d; tmpl18d replica reproduces tgap_tmpl18d.csv to 1.8e-15). tmpl19: rms diff vs tmpl18d 0.071, 202 test top-1 changes; tmpl19a: 0.086, 213.

## t18 pose prior (2026-11-23): tmpl18 = tmpl17 + calibrated-pose-prior feature via identity-only hybrid; held 0.4594 (0.4792/0.4386), dSSE vs tmpl17 -29.7 (-16.3/-13.4), top-1 6 fixed / 2 broken, truth NLL 0.0250 -> 0.0246. NOT submitted
- **Search box is not too tight** (`src/t18_labfit.py`: 4100 labeled non-held images, 4/class, fitted to their TRUE class with a wide box: coarse +-180 deg, scale 0.45..2.0, refine a2 with no angle penalty, scale 0.4..2.2, blur 0.05..3, |t| 14, shear sd 0.4; `src/t18_posedist.py`). Beyond the standard box: |ang| > 95 0.8%, scale < 0.62 0.1%, > 1.45 0.07%, blur > 1.6 0.07%, |t| > 9 1.9% (soft limit anyway), shear > 0.3 0.05%. |ang| density falls 0->90 (17.2% per 10 deg at 0-10, 5.4% at 80-90; held in-scope truth fits are flat, i.e. scope selects rotated images); scale 1%/99% 0.68/1.34; blur 0.41/1.19; |t| 99% 7.9. The t14 "truth fits at limits" are search failures (local optima), not the box: no wider refit was run.
- Pose prior (`src/t18_prior.py`): independent 1-D KDEs of |ang|, log scale, blur, tx, ty, log aniso, shear from those fits; logprior per a2gxd row; per (image, class) best row under s + w*logprior -> out/t18/prior_{held,test}.pkl (+ prior_dense_held.pkl from the t14 held dense refit). Labeled truth fits: median logprior -2.3; held candidate fits (mostly wrong classes) mean -11.5.
- Screens (`src/t18_rerank.py`, = t17 Ctx + sets prior:<w>:<pg|dpg|lpp>, pdense:<dg|dgp|dgpm|dim|dh|dmt>, cfg keys ens (prob-mean of members) and hyb [base, new, m] (new model's top-m class probs, base shape for the rest); 20 fold seeds; logs out/t18/screen{1..5}.log; dSSE vs tmpl17): lpp alone -11.7 (-16.1/+4.4), seed 100 -17.8 (-15.7/-2.1); prior-adjusted gap pg w1 +4.0, w0.5+lpp -19.4 (-32.7/+13.2). **hyb [tmpl17, +lpp, m2] -29.7 (-16.3/-13.4); seed 100 -32.2 (-12.9/-19.3); T0.9 -28.4, T1.1 -30.9; new l2 0.002 -34.2 (-18.4/-15.9); m3 -24.2; m1 -21.7 but 13 fixed/10 broken.**
- Dense refit + prior (held only): dense truth-blind refit with the prior (dgp) still +111.5 (+58/+54) as plain features although truth NLL -0.0014 and 11 fixed / 4 broken; with coverage fix + gap-change term (dgpm+dim+dh+dmt) +87.8 (-46.4/+134.3), NLL -0.0024, 15/5. Decomposition: rows whose images' truth prob moves > 0.05 improve (-57), the damage (+111) is in rows with no identity change (wrong-mass redistribution). **hyb [tmpl17, dense dmt, m1] -30.8 (-48.3/+17.5), NLL -0.0017, 14/5; fold seed 100 -91.8 (-109.4/+17.7); on top of tmpl18 (hyb [tmpl18, dmt, m1]) -39.3 (-50.7/+11.5) / seed 100 -105.9 (-117.4/+11.5), NLL -0.0017..-0.0019, 14-16 fixed / 5 broken.** Needs the test dense refit (Kaggle, below).
- Ensembles: ens tmpl17 l2 0.003+0.002 -5.0 (-4.9/-0.1); + bd +1.5; K16/20/24 +38.9 (t16 features stop at K24). Not used.
- Build: `bash out/t18/finish.sh` (CPU; labfit ~55 min if out/t18/labfit_a2_*.npz missing, prior ~3 min, build ~10 min) -> probs/tmpl18_{unl,test}_top32.npz, submissions/tgap_tmpl18.csv (80000 rows, row_ids checked against tmpl17; tmpl17 replica reproduces submissions/tgap_tmpl17.csv to 1.8e-15; rms diff vs tmpl17 0.030; 145 test images change top-1).
- Kaggle dense test job: `bash out/t18/pipe_dense.sh` (pushes the dataset version, waits until `kaggle datasets files` lists dense_test.npz and status ready, then pushes kernel job dense:test:p2:R16:N16:P3, imports to out/tgpu/t14_dense/test_*). Ran OK: kernel version 7 on the verified new dataset version, 755532 fits in 2665 s on 2 x T4 -> out/tgpu/t14_dense/test_* (4401 test images, same rule as held: 655), `python -I t18_prior.py dense` -> out/t18/prior_dense_{held,test}.pkl. With the test side live (screen6): hyb [tmpl18, dmt, m1] -44.1 (-55.4/+11.3), seed 100 -110.7 (-122.0/+11.3), T1.1 -52.7 (-58.6/+5.9); NLL -0.0017, 14 fixed / 5 broken.
- **tmpl18d** (optional, finish.sh second step) = hyb [tmpl18, dense dmt, m1]: held 0.4581 (0.4724/0.4433), dSSE vs tmpl17 -44.1 (-55.4/+11.3), NLL 0.0250 -> 0.0233, top-1 14 fixed / 5 broken -> submissions/tgap_tmpl18d.csv (rms diff vs tmpl17 0.112, vs tmpl18 0.108; 380 test top-1 changes). Strongest identity gain since tmpl15, but half 2 is worse in every seed/T (+6..+17) and the test change is large; tmpl18 is the conservative pick.

## t17 pixel study + residual features (2026-11-23): tmpl17 = tmpl16 + per-candidate residual features; held 0.4620 (0.4820/0.4412), dSSE vs tmpl16 -21.8 (-20.2/-1.6), top-1 3 fixed / 0 broken. NOT submitted
- **Images carry no class information beyond the binary silhouette** (labeled images, scripts + fits in out/t17/pix/, git-ignored): (a) image-frame vertical intensity gradient inside the blob (voltorb/electrode have opposite colour halves; rotation <= 90 keeps "up") is 0 +- 0.01 for both, same for finizen/palafin, appletun/flapple; (b) labeled images of each pair fitted truth-blind to the union of both classes' variants (`pix/fitlab.py`, refine8 p2), aligned to the canonical mask frame: 5-fold logistic / diagonal-LDA on interior pixels or residuals is at chance (voltorb/electrode acc 0.44-0.51, log loss >= ln 2; class-difference map max |t| 2.9); fitted fg/contrast, bg, sigma, erase, eps do not separate pairs (p 0.1-0.9; blur p 0.002 for voltorb/electrode but pose-feature classifier acc 0.54, ll 0.700); (c) S&P rate and noise sigma do not depend on class (eta2 0.0071 / 0.0095 vs chance 0.0064); class-dependent silhouette gray level (split-half r 0.89) is a shape artefact (lightest = thin sprites: flamigo, inteleon, wingull). Interior residual excess (+0.18 sigma, R^2 1.3) is erasure.
- Aligned-pixel classifiers DO separate finizen/palafin (acc 0.70) and appletun/flapple (0.74), but only via variant choice: palafin images use the shared mask 87/157 and palafin-hero 70/157; finizen uses the shared mask 154/157; flapple/appletun use their own regular masks ~50% and the shared gmax mask 76/72. Within shared-mask images: chance (ll 0.666 vs prior 0.654; 0.714 vs 0.693), diff map max |t| 3.0. latias/latios share 2 masks but use them 0/157 and 1/157. Only other byte-identical cross-class masks: none.
- Implied prior: on finizen/palafin-zero tie rows the finizen share should be 154/(154+87) = 0.64, not 0.5 (`t17_rerank.py` cfg key `ra`). Held (37 tie rows): ra 0.6 -0.5 (-0.5/0.0), 0.64 +0.5, 0.7 +3.3; top-1 3 fixed / 2 broken. Too few held rows to confirm; not used (expected test gain ~0.04 nat per tie image, 284 test tie rows).
- Specialist classifiers per look-alike group: nothing to learn (above), not built.
- Residual features (`src/t17_resid.py` -> out/t17/resid_{held,test}.pkl): at each candidate's a2gxd best fit, render the mask (a2 renderer), LS fg/bg, 3x3-median z: extra = dark mass outside the mask, miss = missing body mass, missb = miss minus the best 2..9 px box (erasure), bnd = boundary residual. 20-seed screens vs tmpl16 (out/t17/screen*.log), T1.0 unless noted: all four -18.8 (-19.6/+0.7), 4 fixed / 0 broken; fold seed 100 -18.5 (-19.8/+1.3); **ex+mi+mb -21.8 (-20.2/-1.6), 3/0; seed 100 -21.7 (-21.0/-0.8), 4/0; T0.9 -22.1 (-18.9/-3.2); T1.1 -21.3 (-20.5/-0.8)**; bd only +1.8; ex+mb -6.8 (-10.0/+3.2); mi+bd -9.2 (-7.1/-2.1); all + l2 0.002 -27.6 (-28.9/+1.3); l2 0.006 +3.8; conf 0.8 -0.9 (-23.0/+22.1). Held truth NLL 0.0251 -> 0.0250 (conf > 0.99 images). The all-four model's top-1 changes: 7 fixed (kabuto<-solosis, solosis<-electrode, claydol<-bronzor, beartic, minior, thwackey, finizen), 1 broken (zweilous), 5 wrong->wrong; gains spread (top 10 rows -49, rest +30).
- Build: `bash out/t17/finish.sh` (CPU, ~25 min) -> out/t17/resid_*.pkl, probs/tmpl17_{unl,test}_top32.npz, submissions/tgap_tmpl17.csv (80000 rows, row_ids checked against tmpl16; tmpl16 replica reproduces submissions/tgap_tmpl16.csv to 2e-15; rms diff vs tmpl16 0.027; 63 test images change top-1). Weights: r_ex -0.09, r_mi +0.16, r_mb -0.36.

## t16 re-ranker tuning (2026-11-23): tmpl16 = tmpl15 widened to top-24 + committee-member features, conf 0.75, T 1.0; held 0.4640 (0.4855/0.4415), dSSE vs tmpl15 -181 (-109/-73). NOT submitted
- `src/t16_rerank.py` (imports t15): `feats` = t15 features at K 24 (or 32) + per-candidate member logps over cnn1/2a/2b/3a/4a/4b/6a/7a/knn2b (mean, std, min, top-1 vote share; set `memb`) + second-best-variant gap (`var`); `screen --cfgs json` evaluates many configs held-only (20 fold seeds, test side from the all-held model) and prints dSSE vs tmpl14 and tmpl15; `build --cfg json`.
- All 20-seed bagged, dSSE vs tmpl15 at the best T (logs out/t16/screen{1..5}.log): **K** 8 +21, 16 -23, 20 -68, 22 -129(memb), **24 -116**, 26 -154(memb), 28 -91, 32 -83 (fold seed 100 repeat of K24: -122). **conf** (K12) 0.5 -13, 0.8 -25, 0.95 -6, 0.99 +2; soft weights (ramp 0.5..1, tc^1) ~-24, same as hard 0.8. **l2** 0.0003 +37, 0.001 +16, 0.01 +4, 0.03 +17 (0.003 stays). **memb** -15 at K12, -20 on top of K24; vote share alone -9; variant gap +12 (rejected); deep flags at K24 +43 (rejected). K24+memb: conf 0.6 -170, 0.7 -176, 0.75 -181, 0.8 -161; l2 0.002 = 0.003. T 0.9/1.0/1.1 flat (1.0 chosen).
- Caveat: the K gain is not identity accuracy (truth NLL and top-1 unchanged); it comes from where the re-ranked wrong mass lands, through the pair mask / soft exclusion, and K12->K24 is concentrated (10 rows give -160, the rest +44). Both halves and both fold-seed sets agree, but expect the public gain to be smaller than the held rate implies.
- Dense refit features (held only, set `dense`): +148 (l2 0.003), +93 (l2 0.03); score blends with the base model at 0.3 / 0.5 weight +54 / +87. Rejected, so the 0.8M-fit test dense refit (out/t14/pipe2.sh) was NOT run.
- Build: `bash out/t16/finish.sh` (CPU, ~15 min) -> out/t16/feat_*.pkl, probs/tmpl16_{unl,test}_top32.npz (final pooled posteriors, not a tgap2 source), submissions/tgap_tmpl16.csv (80000 rows, same recipe as tmpl14/15; rms diff vs tmpl15 0.061).

## t15 learned re-ranker (2026-11-23): tmpl15 = tmpl14 + conditional-logit candidate re-ranker; held 0.4800 (0.5038/0.4550), est public ~89.04. NOT submitted
- `src/t15_rerank.py`: for the 2720 held / 18875 test images with template fits, pooled tmpl14 top-12 candidates (truth in top-12 98.9%) get features: pooled / committee / template-source log probs + ranks, raw template score gap (a2gxd m10 merge) + rank, best-fit pose (|angle|, blur, scale, shear, aniso, eps, sig, erase) with limit hinges (|ang| > 75, blur > 1.5, scale < 0.7 / > 1.35) and gap x pose interactions, IoU with template-top / pooled-top class. Softmax over the 12 (pooled logp as offset, L2 0.003), trained on held images with v3 pseudo truth conf > 0.9; held posterior cross-fitted over 5 folds of battle-graph components and averaged over 20 fold seeds; test = all-held model. Re-ranked mass replaces the pooled top-12 mass (T 1.1), then the tmpl14 tie split.
- Held dSSE -64.6 (-46.0 / -18.6); image truth NLL 0.226 -> 0.193; top-1 in scope 0.925 -> 0.930. Held SSE is dominated by single rows (+-50 each): fold seed alone moves half 1 between -40 and +16 with one seed, so judge with nseed 20 bags. Bagged alternatives: l2 0.001 -55; no look features -47; + deep flags -60; T 1.0 half 1 ~ -1.
- Rejected: sprite-kind one-hots (+8..+36 SSE, overfit); hidden layer (= linear); truth-blind dense refit gap features (held only): image NLL 0.190 -> 0.172 and top-1 +31 net, but held SSE +29..+93 (half 1 +23..+85), so the test dense refit (out/t14/pipe2.sh) was NOT run.
- Build: `bash out/t15/finish.sh` (CPU, ~15 min) -> out/t15/feat_*.pkl, probs/tmpl15_{unl,test}_top32.npz (final pooled posteriors, not a tgap2 source), submissions/tgap_tmpl15.csv (submit recipe identical to tmpl14; the script checks the tmpl14 replica reproduces submissions/tgap_tmpl14.csv exactly). Screen: `python -I t15_rerank.py eval --set base,pose,look --l2 0.003 --conf 0.9 --nseed 20 --Ts 1.0,1.1`.

## t14 look-alike study (2026-11-22): tmpl14 = tmpl12 + finizen/palafin-zero tie split; held 0.4856 (0.5114/0.4584), est public ~88.90. NOT submitted
- finizen/palafin-zero and appletun-gmax/flapple-gmax share IDENTICAL masks (oa/home/fd/bd); appletun AND flapple images both fit only the shared gmax mask; palafin-zero images fit the shared mask (12/14) or palafin-hero (2/14). No scale difference (fitted scale 1.006 vs 1.027, 0.968 vs 0.971; masks are bbox-normalised).
- Tie split (`tgap2 --tie out/t14/tie_tmpl14.npz`: pooled mass of finizen+palafin-zero split 50/50 where both template scores are within 1 nat): dSSE -26.6 (-13.8/-12.8). The same for appletun/flapple HURTS (+33..+49; the committee keeps within-pair log loss 0.60 < ln 2 there), so it is off.
- Precise refit (GPU port cfg p2 = antialiased renderer, verified exact vs CPU refine8 p2 (`src/t14_check.py`); all variants, coarse top-32 + exact/jittered a2gxd starts; `src/t14_data.py`, kernel job prec) of the confusable sets (`src/t14_sel.py`, IoU >= 0.75): no discrimination (electrode/voltorb within-set acc 0.42 -> 0.26, appletun/flapple 0.25 -> 0.21); replacing template differences in C: +63 SSE (G 1), +5 (G 0.5). Rejected.
- Truth-rank >= 5 errors: dense p2 refit puts the truth above the pooled top-1 in 71/137 wrong held images (odd poses: |angle| near 90, blur at the bmax limit, scale at the limits; 7 are outside template scope, pooled p >= 0.99). But a truth-blind dense refit of the pooled top-8 (p1 < 0.98; `t14_data.py --pre dense`, held fitted locally) inflates wrong classes too: G 1 +77, G 0.5 -7.6, G 0.3 + tie -39.6 (-19.1/-20.5) vs tie alone -26.6. The test side (0.8M fits, kaggle/tgpu/ds/dense_test.npz, out/t14/pipe2.sh) was NOT run: the kernel started on the old dataset version (the status check said ready too early). To retry, rm out/t14/{ds2,k2}_pushed and wait longer after the dataset push.
- Generator usage prior per sprite kind (Gen I/II uses only oa, home, sg_rgf/rbf/gsf, homef; version sprites almost never): `t14_score.py --vp use:8` -5 SSE but halves -65/+60. Rejected.
- Build: `bash out/t14/finish.sh` -> probs/tmpl14_*, out/t14/tie_tmpl14.npz, submissions/tgap_tmpl14.csv.

## t13 study (2026-11-22): next-lever search on tmpl12. No gain found, tmpl13 NOT built
- Decomposition of the tmpl12 held replica (`src/t13_erran.py cache|decomp`, pseudo-truth v3_top): held 0.4879, MSE 0.238. Rows with a misidentified image (1.99% of rows, 215 wrong images, 99.0% top-1) carry **84.6% of SSE** (one_wrong 75.3%, both_wrong 9.3%). Rows with both IDs correct: RMSE 0.194, 15.4% of SSE (true-ID matrix error 0.125, MSE 0.0153; posterior spread 0.0211). Oracles: all IDs correct **0.250**; perfect matrix at the true pairs 0.465; both 0.075. Binomial noise floor (wins/2048) is 0.053. **Recognition is still the bottleneck.**
- One flipped held row is about 0.005 held RMSE, so judge small levers by row-level dSSE, not by the headline number.
- Tried, no gain: v4 pseudo labels (tmpl12 prior on held images, `t13_pseudo.py --hprior`) 0.4919-0.4930 (one row); 67/class balancing in BP 0.4880; 6-seed held-clean matrix 0.4875 (0.5138/0.4596; the seed-variance estimate says infinite seeds give about -0.0009 matrix MSE); v3-label matrix 0.4905; soft count balancing of test posteriors (`t13_bias.py`, fit on test, checked on held) +42 SSE at s 0.5, worse at larger s; group-only balancing for voltorb/electrode +36 SSE; iterated cavity in-set exclusion (`t13_iter.py`) +19..+73 SSE; ks 16 0.4875 (noise).
- Structure facts: labeled images are exactly 157 per class and unlabeled exactly 67, but test is multinomial (tmpl12 top-1 count std 11.75 vs 12.49 expected). Test images appear in exactly one battle and never in train, so battle outcomes cannot inform test identities. The pair mask already fixes 99/243 wrong held image slots. Confident held errors (144) include finizen/palafin-zero 13, voltorb/electrode 13, appletun/flapple 9 and round blobs about 10; within-group accuracy is near chance. Calibration: obs MSE is about posterior variance except in the var 1-4 bin (5.1 vs 1.9).

## RESUME HERE (tmpl7, 2026-11-20)
- **Best public 90.40: tmpl19a** (submitted 2026-11-24 21:36; held 0.4453). tmpl19 (same time) 90.40 (90.395; held 0.4476). Previous 90.24 tmpl18d (held 0.4581), 89.88 tmpl18, 89.73 tmpl16. Widened dense refit: held -0.011 gave only +0.16 public (~15x), smaller than tmpl18->18d.
- **tmpl12 (2026-11-22, NOT submitted): held 0.4879 (0.5136/0.4607)** vs tmpl11gx 0.4911 (0.5150/0.4659) -> est public ~88.35 formula / ~88.69 scaled from tmpl11gx. GPU deep search (out/tmpl12/pipe.sh; src/tmpl12_data.py + kernel job `deep`): in-gap pairs (gap 20 of a2gx fits; held 12k / test 86k pairs) got coarse top-24 over ALL variants minus fitted starts (best 12 new) + 8 jitter restarts around the pair's best fits (1.82M fits, ~92 min on 2xT4) -> merged out/tmpl12/a2gxd. Using the deep fits raw HURTS (held 0.5138: more starts inflate wrong classes on a few images); accept a deep improvement only beyond a 10-nat margin (score = s_a2gx + relu(s_deep - s_a2gx - 10); m6..m25 all ~0.488-0.489, both halves + cross-fit better). K48/K64 useless: pooled candidates are top-32 only and only 2/2720 held truths are outside them. Calibration (src/tmpl12_cal.py): beta/clip/bk/T/a_s at optimum; silhouette-IoU softening of template gaps helps half 1 but hurts half 0 (rejected). Build: `cd src; python -I tmpl12_cal.py --cfg2 tmpl12/a2gxd --tag tmpl12 --variants std --Ts 1.0 --grid 0.5:7:2:0:0.9:m10; python tmpl10_pool.py --tags tmpl12 --variants std --Ts 1.0 --save; python tgap2.py submit --tags tmpl12 --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --out ../submissions/tgap_tmpl12.csv`.
- **Best public 88.06: tmpl9** (`submissions/tgap_tmpl9.csv`, submitted 2026-11-22 00:20 at user's request; held 0.5350, formula est 87.1 -> sprite-source gains again beat the held estimate by ~1). Default: no submissions unless the user asks.
- **Best public 88.61: tmpl11gx** (submitted 2026-11-22 02:22 at user request): GPU K32 search with tmpl8+tmpl9 variants (tmpl10gx fits out/tmpl10g/a2gx, from out/tmpl10g/pipe.sh) + committee-only 2-source pool (tmpl10_pool.py). Held **0.4911 (0.5150/0.4659)** vs tmpl9 0.5350 -> est public ~88.1 formula / ~89.2 scaled from tmpl9's 88.06. Build: `cd src; python -I tmpl9_eval.py --root tmpl10g --cfg a2gx --tag tmpl11gx --lam 1.2 --beta 0.5 --clip 7 --bt 0.9 --bk 2 --pen as_=200 --newpen 0,0,0,1,1,0,0; python tmpl10_pool.py --tags tmpl11gx --variants std --Ts 1.0 --save; python tgap2.py submit --tags tmpl11gx --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --out ../submissions/tgap_tmpl11gx.csv`. Others: tmpl10g 0.5048 (6-src pool), tmpl11g 0.5025, tmpl10gx 0.4966.
- tmpl10c (2026-11-22): same tmpl9 template source, pool = committee + template only (6-source pool overfit: half cross-fit 0.5306/0.5540; flat deltas). Held 0.5305 (0.5443/0.5163) vs 0.5350 -> est ~+0.12 public. NOT submitted. `bash out/tmpl10/finish.sh` (uses src/tmpl10_pool.py; tgap2 fit crashes on 2-source unions). Remaining held template errors (170/2350 in scope): 87 near ties (55 near-identical silhouettes), 17 truth not in candidate set, 13 >30 nats; bigger gap useless; R=4 test refit 0.5285 (half 1 tie, ~3 h CPU, prepared: src/tmpl10_r4.py).
- **tmpl9 BUILT (05:45 UTC):** `submissions/tgap_tmpl9.csv`, full held **0.5350 (0.5495/0.5200)** at T1.0 (T1.1 0.5332) vs tmpl8 0.5748 -> est public ~87.1 by formula (tmpl8 beat its estimate by ~0.4, so maybe ~87.5). NOT submitted. Note odd tgap pool weights (w committee -0.60, cnn1 +0.27, tmpl9 1.36); worth sanity-checking before relying on it. GPU K32 run (tgpud, no tmpl8/9 variants) held 0.5654 vs 0.5756 same-recipe -> independent gain; combine with tmpl9 next. all.sh chunk-count bug fixed (grep filtered 'tmpl9' paths).
- **STOPPING POINT 2026-11-21 03:25 UTC.** Best public 86.54 (tmpl8). Next candidate **tmpl9** (Sugimori watercolor artwork variants for Gen I/II: PokeAPI other/official-artwork/versions/generation-i/{red-and-green,red-and-blue}, generation-ii/gold-and-silver): held screen 0.5286 (0.5414/0.5156) vs tmpl8b 0.5714 -> est public ~87.2-87.3. Not submitted.
  Detached jobs (die if the container is reclaimed; all are resumable):
  1. tmpl9 test fits + auto-finish: `nohup setsid bash out/tmpl9/all.sh > out/tmpl9/all.log 2>&1 &` (12/48 chunks at 03:20; ~400 s/chunk, 2 procs). Writes probs/tmpl9_* and submissions/tgap_tmpl9.csv; full held in out/tmpl9/all.log. Manual finish once 48 chunks: `bash out/tmpl9/finish.sh`.
  2. GPU big search (K32) Kaggle kernel friedmanmaxcornell/pokewars-tgpu + collector `nohup setsid bash out/tgpu/pipe2.sh > out/tgpu/pipe2.log 2>&1 &` (skips push if out/tgpu/k2_pushed exists). Writes out/tgpu/tgap_tgpud.csv (tags ...,tgpud, built on tmpl6/7sh recipe without tmpl8/9 variants). Held run1: proxy nll 406 vs 476.
  3. tmpl7s (in-fit shear) STOPPED at 40/48 (low value, expected ~tie with tmpl7sh); resume `nohup setsid bash out/tmpl7/finish_s.sh > out/tmpl7/finish_s.log 2>&1 &`.
  Next ideas: combine tmpl9 variants with the GPU K32 search; gap >100 and 4 starts on test (+0.002 held); inspect remaining 65 Gen 1 template errors.
- tmpl9 (2026-11-21): MISSING GEN I/II SOURCE FOUND = Ken Sugimori WATERCOLOR artwork (PokeAPI sprites repo other/official-artwork/versions: generation-i/red-and-green, red-and-blue (151 each), generation-ii/gold-and-silver (100 new species)). Truth-fit screen on 750 non-held labeled Gen I/II train images (src/tmpl9_src.py, out/tmpl9/src): rg explains 18% / rb 19% (disjoint, 36% together) of Gen 1 images with gains up to 600 nats, gs 20% of Gen 2. Null (<0.5% gain>20): dream-world, showdown, BW animated/back/female, LGPE, X/Y, ORAS, USUM, SwSh, BDSP, PLA, crystal/emerald animated, female sprites; mirrors already handled (tmpl9_flip.py: 6/1638). Held screen (hs.sh) tmpl9b 0.5286 (0.5414/0.5156) vs tmpl8b 0.5714 (pairs within 100 nats; gap 30 only 0.5468; R=2 starts 0.5305 = what test uses). Template-only held errors Gen1 240->65, Gen2 39->11. Build: masks `python -I src/tmpl9_masks.py` (needs sparse checkout incl. other/official-artwork/versions), test fits `nohup setsid bash out/tmpl9/run_sg_test.sh` (resumable), then `bash out/tmpl9/finish.sh` -> probs/tmpl9_*, submissions/tgap_tmpl9.csv (NOT submitted).
- **Best public 86.54: tmpl8** (`submissions/tgap_tmpl8.csv`, submitted 2026-11-21 00:53 at user's request; the formula predicted ~86.1-86.2, so Gen I/II sprite variants help public more than held shows). Default remains: no submissions unless the user asks.
- tmpl8 FINAL (2026-11-21): old game-version sprites (Gen I/II red-blue, yellow, rg-jp, gold/silver/crystal fronts+backs, species<=251; 2926 new masks; vpen 1) on tmpl7sh recipe. Full held 0.5748 (0.5959/0.5530) vs 0.5756 -> est public ~86.10-86.20 (not submitted). `bash out/tmpl8/finish.sh`; masks need sparse PokeAPI sprites checkout at /home/user/pokeapi/sprites. Gen 1 = 44% of held errors; ~half still unexplained (other sprite sources: showdown, gen V, rg-jp backs). Antialiased rendering: +40 nats on clean images but no held gain (p2 0.5866).
- 23:30 UTC: tmpl8 (older PokeAPI artwork revisions + extra forms as variant masks) held screen tmpl8c 0.5713 (0.5923/0.5495) vs tmpl7sh 0.5756 -> est public ~86.19; test fits for new variants running (out/tmpl8/run_nv2_test_*.log). tmpl7s (in-fit shear) test refit PAUSED with SIGSTOP at 34/48 chunks to free CPU (resume: `kill -CONT <pids of tmpl7_run.py test>`, or if killed rerun `nohup setsid bash out/tmpl7/finish_s.sh`). GPU port (src/tgpu_*) verified exact vs CPU, blocked by Kaggle weekly GPU quota (30 h used).
- **NO MORE KAGGLE SUBMISSIONS** (user instruction 2026-11-20). Keep building models; estimate public from held with: public ~= 100.99 - 25.9 * held (fit on 7 submitted pairs tmpl4..tmpl7sh4, held 0.574-0.616; residual sd ~0.07, i.e. +-0.15 public 95%). 0.01 held ~= 0.26 public.
- Best public: **86.09** (`submissions/tgap_tmpl7sh.csv`): tmpl7 blur weight + post-hoc shear penalty 200/2*shear^2 on every fit (tags cnn1,cnn2a,cnn3a,knn2b,tmpl7sh, T 1.0, a_s 1.0); held 0.5756 (0.5983/0.5520). Rebuild `bash out/tmpl7/finish_sh.sh`. Shear-strength probes: 100 -> 86.05 (tmpl7sh1), 200 -> 86.09, 400 -> 86.09 (tmpl7sh4): plateau. In-fit shear cfg s test refit running (`out/tmpl7/finish_s.sh`, log finish_s.log; resume with nohup setsid bash out/tmpl7/finish_s.sh). Shear prior helps public despite held half 1 noise; next: in-fit shear cfg `s` test refit (held 0.5766) may add more.
- Best public: **86.00** (`submissions/tgap_tmpl7.csv`): tags cnn1,cnn2a,cnn3a,knn2b,tmpl7, T 1.0, a_s 1.0; held 0.5795 (0.6083/0.5492). Rebuild: `bash out/tmpl7/finish.sh`. Previous 85.91 tmpl6 (held 0.5876), 85.33 tmpl5.
- tmpl7 (post-hoc on the tmpl6 cfg a2 fits, no test re-scoring needed): template weight shrinks with the image's best-start fitted blur, beta_eff = beta / (1 + 2 relu(blur - 0.9)), beta 0.5 (lam 1.2, clip 7). Truth-proxy analysis: template-only error is 7.5% at blur < 0.8 but 68% at blur > 1.2. Held **0.5795 (0.6083/0.5492)** vs tmpl6 0.5876 (0.6199/0.5533). Build + submit: `bash out/tmpl7/finish.sh` -> probs/tmpl7_*, `submissions/tgap_tmpl7.csv` (NOT submitted yet). Screening helper: `bash out/tmpl7/hs.sh TAG <tmpl7_eval args>`.
- Blur prior (one-sided, post-hoc) ~neutral on held; extra shear prior (post-hoc as_=200..400 or spike-and-slab) improves half 0 by ~0.02 but worsens half 1 by ~0.01 (3 battles). Noise model checked: homoscedastic fg vs bg once clipping is accounted for.
- In-fit spike-and-slab shear (src/tmpl7_lib.py refine7, `tmpl7_run.py held --cfg s`, out/tmpl7/s) + blur weight: held 0.5766 (0.5980/0.5544): better overall and in half 0, but half 1 is worse than 0.5533, so no test refit was run. `sb` (+ blur prior in the fit) was stopped after 1 chunk, with a worse truth gap.

## RESUME HERE (end of session 2, 2026-11-19)
- Best public: **85.91** (`submissions/tgap_tmpl6.csv`, 2026-11-20): `cd src; python tgap2.py submit --tags cnn1,cnn2a,cnn3a,knn2b,tmpl6 --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --out ../submissions/tgap_tmpl6.csv`. Held 0.5876 (0.6199/0.5533). tmpl6 = refit of all tmpl5 starts with refine6 (src/tmpl6_lib.py): edge-jitter variance sig^2+(0.25|grad mu|)^2 inside the likelihood and the tmpl5 EB erasure marginal inside the fit objective (from step 34); fixed double-counting in the two-rectangle term (`two='excl'`, cfg a2; the old `log pe2 + 2 lm` made the in-fit version collapse). Recal lam 1.2 beta 0.45 clip 7 (`python tmpl6_eval.py --cfg a2 --tag tmpl6 --lam 1.2 --beta 0.45 --clip 7`); test refit `out/tmpl6/chain_test.sh` (~4 h, resumable), full pipeline `out/tmpl6/finish.sh`. Untested next: blur prior (`bpen` in refine6; truth-fit blur mean 0.84 vs generator ~0.76). Previous: 85.33 tmpl5 (held 0.6019), 85.08 tmpl4 (held 0.6161).
- PAUSED 2026-11-20 (user out of usage). Next steps when resuming:
  1. tmpl5 agent (shape-mismatch / erasure-model diagnosis) was stopped early; only diagnostics exist (src/tmpl5_*.py, out/tmpl5/). Re-launch with the same brief: diagnose tmpl4's ~134 "confidently wrong" held images (template prefers wrong class by >10 nats even with 48 starts / ±10 px), check erasure model vs src/gen_model.py, add missing sprite variants; rescore test only if held < 0.6161 in both halves.
  2. Colab run colab2l4 (cnn7a recipe, seed 2, L4, ~103 epochs; local desktop session) expected done ~02:15 local 2026-11-20 -> MyDrive/pokewars/runs/colab2l4. User downloads; then `bash colab/collect.sh colab2l4 <dir>` and add as a separate tag: `tgap2 fit/held --tags cnn1,cnn2a,cnn3a,knn2b,tmpl4,colab2l4 --hpseudo ../out/pseudo3/v3_noheld_top.npz` (adding to the pool avoids re-running the ~4 h template rescoring). Only helps if val clearly > 0.95.
  3. Kaggle GPU quota probably mostly spent this week (cnn4a/b, cnn6a, cnn7a ≈ 28 h); Kaggle 2xT4 is CPU-bound for cnn7a (1100 s/epoch vs 216 s on Colab L4).
- Prev best 84.73 (tmpl3, held 0.6423).
- Prev best 82.46 (tmpl2).
- HELD PROTOCOL FIX: `tgap2 held` ignored --pseudo (used cached old pseudo_cc_noheld mask). Use `--hpseudo ../out/pseudo3/v3_noheld_top.npz` to match the submit recipe: current best held = **0.7205 (0.7927/0.6403)**. Compare future experiments against that.
- pseudo5 (v3 + tmpl2 rescoring of non-held unlabeled, src/pseudo5.py, tmpl2_unl.py, out/pseudo5/): no gain (0.7205) — battle results already pin nearly all labels (only 21 changed). Keep v3 + matrix_ens_ps3.
- cnn6a (synthetic sprites, old generator; val TTA 0.935) collected -> probs/cnn6a_*. No gain: held 0.7213 vs 0.7205 (pool weight -0.32). Not submitted.
- cnn7a (tier generator + ±90 aug; only 19 epochs at ~1100 s/epoch on 2xT4 — undertrained; val 0.933, best TTA = old5, rotation TTA views hurt) -> probs/cnn7a_*. No gain: held 0.7213 vs 0.7205. Lesson: ~93-95% CNNs add nothing on top of tmpl2+committee; a new CNN must be clearly stronger (longer training) to help. Colab priority: long A100 run (colab queue #2/#3) over extra seeds.
- Colab (local desktop session): run tag colab2l4 = colab/train.py --seed 2 --budget_h 6.5, WRN-16-8, L4 bf16, started ~13:50 local 2026-11-19; outputs to user's Drive MyDrive/pokewars/runs/colab2l4 (user must download, then `bash colab/collect.sh colab2l4 <dir>`). Account showed only ~15.5 Colab units. The local session also submitted committee+cnn2b by mistake (public 79.07) on 2026-11-19.
- Prev best 82.16 (tmplR, ±60 template).
- KEY FINDING (src/gen_model.py, out/gen/): real images come from 3 difficulty tiers (~0.15/0.35/0.49); rotation ±30/±60/±90 uniform; σ, blur, contrast, shift, S&P co-vary by tier. ~1/6 of images rotated >60° — our CNN aug (±32, tail ±60) and template grid (±60, heavy priors) miss them. Template with ±90 grid + relaxed priors: labeled-hard acc 0.857 -> 0.957. In flight: tmpl2 rescoring (CPU agent) and kaggle/cnn7a (tier generator + ±90 aug/TTA).
- cnn4a/cnn4b (WRN-16-8, val TTA acc 0.951/0.946) collected -> probs/cnn4{a,b}_*. Neither adds anything: held 0.7533 / 0.7536 (with both) vs 0.7523 baseline. Not submitted. cnn6a (synthetic sprites) pushed 07:28 UTC.
- Prev best 82.06 (`tgap_knn2b_v3_m6.csv`, same command without tmplR).
- Template finding: template LL is near-perfect on synthetic data from the inferred corruption model but only ~52% on real hard images -> real low-SNR generator differs from the inferred model (synthetic CNN data may be too easy).
  knn2b = kNN over cnn2b embeddings (`src/knn_embed.py`, `src/knn_score.py`), replacing cnn2b. The matrix retrained on v3 labels is worse on held (0.7598 vs 0.7568), so keep ps3.
  `HM=<file>` env var picks the held matrix in tgap2.py.
- Still running when the session ended; check these first:
  - Kaggle `pokewars-v4-cnn4a` (WRN-16-8, ~07:00 UTC) and `pokewars-v4-cnn4b` (seed 1, v4 labels, ~08:00 UTC).
    Collect each into a fresh out/cnn4X dir (it writes top-32 files directly, so no topk step), copy to probs/cnn4X_*.
    Then run `cd src && python tgap2.py profile/fit/held/submit --tags cnn1,cnn2a,cnn2b,cnn3a,cnn4X` (it maps over-confident sources automatically). Re-tune T on held.
  - Local background job: out/mat2/v3.sh trains hyb2 matrices on v3 pseudo-labels (v3nh1-3 held-clean, v3all1-3 for test).
    Compare `v3nh` vs `fin_nh_ens_M` on held, and use the v3all ensemble if it is better.
- Untested candidate: knn2b (cnn2b-embedding kNN; `probs/knn2b_*`) gives held −0.004 when replacing cnn2b, all of it in one split half.
  `python tgap2.py submit --tags cnn1,cnn2a,cnn3a,knn2b --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --out ...` — not yet submitted.
- Biggest lever: synthetic training data from PokéAPI sprites (user approved; **disclose in the supplement form**). The provenance subagent was building full masks, a class_to_dex check and the kaggle/cnn6a kernel.
  Its scripts are in out/provenance/scripts (synth.py v3 generator) and kaggle/cnn6a/ if present. Check what exists, finish it, upload kaggle/sprite_masks_ds as a private dataset, and push cnn6a when a GPU slot is free (max 2 concurrent).
- kaggle/cnn5a (noise-robust kernel by a subagent) may be unfinished; check that its SMOKE run passes before pushing.
- Target: ~99.7% held top-1 (now ~97.4%). Error is concentrated in low-SNR images (see "Error decomposition").
- research/recognition_plan.md has the prioritized techniques. Its citations are unverified.

Goal: public score > 90 (RMSE < 0.438). User authorized autonomous iteration and up to 20 Kaggle submissions/day.
Stay well under the user's weekly usage limit (they set a max of 80%).

## Best so far
Public **81.97** (`submissions/tgap_cnn3a_v3_m6_T10_as1.csv`):
`cd src && python tgap2.py submit --tags cnn1,cnn2a,cnn2b,cnn3a --T 1.0 --a_s 1.0 --matrix matrix_ens_ps3.npy --pseudo ../out/pseudo3/v3_top.npz --out OUT`.
- `tgap2.py` (subagent) auto-maps sources whose held/test top-1 confidence differs (KS > .03: committee, cnn3a), with pool weights fit on held (`out/tgap/pool_<tags>.npz`).
- Use `profile` / `fit` / `held` / `submit` modes for new tags such as cnn4a.
- `models/matrix_ens_ps3.npy` = 6-seed hyb2 ensemble (public +0.01 over the 3-seed one).
- Held predicted −0.017 RMSE (+0.4) from cnn3a, but public gave only +0.14, probably because cnn3a's test errors correlate with the committee's (it trained on committee-derived test labels).

Public **81.82** (`submissions/tgap_v3pseudo_T105_as1.csv`): the tgap recipe below plus `--pseudo ../out/pseudo3/v3_top.npz`.
v3 pseudo-labels (`src/pseudo3.py`, subagent): pooled CNN prior at T 2, robust Gaussian+uniform likelihood (sigma .15, eps .02), loopy BP with cavities.
Held soft-mask RMSE 0.8496 → 0.8353, but public only +0.02: on test the mask is dominated by the 80k test-pair exclusions.
Build: `cd src && python pseudo3.py --mode full --lik mix --sigma 0.15 --T 2.0 --out ../out/pseudo3/v3_top.npz`.

Public **81.80** (`submissions/tgap_p1_T105_as1_m2.csv`): `cd src && python tgap_submit.py OUT --T 1.05 --a_s 1.0 --map p1` (subagent).
**Cause of the held/test gap:** committee test posteriors are over-confident in the low-confidence tail (agreement with cnn2b at committee conf 0.5–0.8 is 0.34 on test vs 0.66 on held).
Fix: quantile-map committee test top-1 probabilities onto the held distribution (`tgap_lib.p1_map`), then use held-tuned T and a_s.
Tune on held with the test battles added as extra exclusion rows (`tgap_held.py`). This replaces LB probing of T. The variant with a_s .5 and T 1.0 scored 81.78.
Transfer rule for new models: map any source whose held and test confidence profiles differ (cnn3a/cnn4a trained on test pseudo-labels) before pooling.

Public **81.57** (`submissions/pool2_all4_T18_m2.csv`): the pool2 recipe below plus `--matrix matrix_ens_ps2.npy`.
That matrix comes from `src/hyb2.py` (matrix subagent): ep120, lr 6e-3, clip 1, 3 seeds. True-ID val 0.116 vs 0.161; held −0.006.
Commands are in out/mat2/fin.sh. The held-clean twin is `out/mat2/fin_nh_ens_M.npy`.

Public **81.46** (`submissions/pool2_all4_T18.csv`): NLL-fit log-linear pool (`src/pool2.py`, subagent) of committee+cnn1+cnn2a+cnn2b.
Weights are 1.05 / −0.255 / 0.112 / 0.403, plus missing-class penalties.
`cd src && python pool2_submit.py OUT --tags cnn1,cnn2a,cnn2b --model loglin --params ../submissions/pool2_all4_T10.csv.pool2.npz --T 1.8` (fitting from scratch takes ~10 min).
Public by T: 1.0 → 80.66, 1.5 → 81.38, 1.8 → 81.46, 2.2 → 80.79 (optimum ~1.7–1.8). Held (soft, crossT) 0.8564 vs 0.8647 for the old recipe.
- Caveat: cnn3a and cnn4a trained on confident TEST pseudo-labels, so their test posteriors will be over-confident relative to held. Don't fit their pool weights on held naively.

Public **81.12** (`submissions/soft_cnn2b_wc85_T12_as05.csv`): `cd src && python softmask_submit.py OUT --cnn cnn2b --wc 0.85 --T 1.2 --a_s 0.5 --T_s 0`.
**Test wants a much higher temperature than held.** Public score by T: 0.7 → 80.15, 0.8 → 80.40, 0.9 → 80.64, 1.0 → 80.85, 1.2 → 81.12, 1.5 → 80.97. On held the best T is 0.7–0.8.
- The committee's test posteriors are overconfident compared with held (10th-percentile top-1 confidence 0.975 vs 0.90), even though its agreement with cnn2b is the same (95.5%).
  cnn2b's confidence profile is identical on held and test.
- Tempering the committee alone (`--tc 1.3`, held-optimal T .8) gives 80.95, worse than a global T of 1.2. The soft mask's same-set term on test (80k rows) is probably over-sharp too.
  For new sources, start from T ≈ 1.2 on test.
- Output calibration (`src/calib.py`, from a subagent): held CV 0.8661 → 0.8611, but public 80.06 at T .8, so it did not transfer.

Public **80.40** (`submissions/soft_cnn2b_wc85_T08_as05.csv`): `cd src && python softmask_submit.py OUT --cnn cnn2b --wc 0.85 --T 0.8 --a_s 0.5 --T_s 0`.
cnn2b (w96) val 95.5%. Held with the hard mask: committee+cnn2b wc .85 T .8 = 0.8699. Adding cnn2a to the pool does not help (0.8743).

Earlier best: Public **80.36** (`submissions/softmask_wc80_T075_as05.csv`): soft pair mask (subagent, `src/softmask*.py`, `src/softpseudo.py`):
`cd src && python softmask_submit.py OUT --wc 0.8 --T 0.75 --a_s 0.5 --T_s 0` (needs `out/softmask/pseudo_cc_top.npz` from `python softpseudo.py --out ../out/softmask/pseudo_cc_top.npz`).
Soft-mask variants on public: a_s 1 → 80.33; tuned (wc .85, T .65, a_s 2, T_s 1.5) → 79.92. The same-set term is over-strong on the 80k-row test set, so keep a_s ≤ 1.
Previous: 80.31 hard mask + cnn2a pool (`make_submission.py OUT --pseudo pseudo_cc.npz --excl 0.9 --matrix matrix_ens_ps.npy --T 0.75 --cnn cnn2a --wc 0.8`, held 0.875).
History: 78.42 → 79.39 (mask) → 79.40 (excl) → 79.83 (matrix) → 80.31 (cnn2a pool).
Leaderboard on 2026-11-18: 1st place 85.83; we are ~5th.

## External data decision (2026-11-19)
- The images are silhouettes of PokéAPI official-artwork/HOME renders, including alternate forms (provenance subagent; evidence and scripts in out/provenance/, which is git-ignored).
- The rules are silent on external data. **The user decided to use the sprites for synthetic training data and will disclose this in the supplement form.**
- Inferred corruption: flip, rotation ±30° (sometimes 60°), scale 0.65–1.25 (up to ~1.4 with cropping), shift ±5 px, blur 0.3–0.9 px, random erasing ~45%,
  background 180–230 and silhouette 45–135 gray, Gaussian noise σ 13–37, salt and pepper at exact values 245 and 25 (0.5–2.5%).
- In progress: full sprite masks, a class_to_dex check, and a synthetic-data GPU kernel (kaggle/cnn6a).

## Error decomposition (subagent, `src/erran.py`, out/erran/)
- Held replica 0.757. About 85% of SSE is from 1.4% of rows (flips) caused by one misidentified image. Rows with both images correct have RMSE 0.26; true-ID matrix error is ~0.13–0.15.
- Oracle: RMSE 0.438 (score 90) needs ~99.6% held top-1 (now ~97.4%); aim for ≥ 99.7%. Optimal T falls from 1.0 to 0.5 as accuracy rises, so re-tune T for each model.
- Errors concentrate in low-SNR (noisy) images: the lowest-SNR third holds 70% of wrong images; error by SNR decile runs from 7.4% to 0.3%.
  Next CNN round: heavier-noise augmentation, oversample noisy images, more TTA, maybe a denoise/median-filter channel. Track error on the lowest-SNR third (now 5.6%; it needs ~1%).
- Confusions are spread out: 507 distinct pairs among 557 errors. The few systematic ones are voltorb/electrode, finizen/palafin, flapple/appletun and solosis.
- The posterior is well calibrated. Confidence-dependent T and confusion smoothing gave nothing.

## In flight (session 2)
- cnn3a done: val 95.8% (TTA); held pool wc .7 = 0.8633, the best single CNN. It trained on test pseudo-labels, so its test posteriors need p1 mapping; the tgap subagent is integrating it.
- `pokewars-v4-cnn4b` (WRN-16-8, seed 1, 6.5 h budget) pushed ~01:30 UTC 11-19 with dataset `pokewars-v4-pseudo-labels` (`kaggle/pseudo_ds3`).
  Its test labels require committee, cnn2b and cnn3a to agree with pool conf > .9: 148k labels, 99.94% on the held proxy.
- `pokewars-v4-cnn4a` (`kaggle/cnn4a`, WRN-16-8 on T4×2, EMA, noise-matched augmentation, wall-clock schedule) was pushed 23:30 UTC and should finish ~07:00 UTC 11-19.
  It writes top-32 outputs directly. Kaggle allows only 2 concurrent GPU sessions.
- `pokewars-v2-cnn2b` (w96, 120 ep), expected to finish ~23:30 UTC. Collect it like cnn2a: `out/cnn2b`, then topk → `probs/cnn2b_*`, copying both `unl_names.csv` and `test_names.csv`.
- `pokewars-v3-cnn3a` (`kaggle/cnn3a`, pushed ~21:45 UTC, expected ~3.5 h). Trains on labeled data + dataset `pokewars-v3-pseudo-labels`:
  46k unlabeled-train labels (`pseudo.py --tags cnn2a`, held images excluded) plus 150k confident test labels (committee+cnn2a pool > 0.9; about 99.9% accurate by the held proxy).
  It uses 10-view TTA and writes `test_top32.npz` / `unl_top32.npz` directly, so no topk step is needed.
- Images are now local: `data/images/{train,test}_u8.npy` (+ `_names.txt`, git-ignored), built by `src/pack_images.py` from the competition zip.
  They are 32×32 grayscale silhouettes under heavy noise (affine transforms, flips, contrast, salt-and-pepper). There are no duplicates between test and train.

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
- Mask built from cnn2a-prior pseudo-labels: no gain. Mask conf 0.99 is the sweet spot; 0.95, 0.999 and 0.9999 are all worse.
- Per-class battle counts fit a random pair graph (total std 15.4 vs binomial 15.2), so there is no counting constraint to exploit.
- Re-running pseudo.py with the new matrix (`--matrix`) gave a slightly worse mask: held 0.8866 vs 0.8851. Keep `pseudo_cc.npz` (old matrix, sigma 0.4).
- CPU-side levers are now worth only ~0.01 held RMSE each. Score 90 needs ~99%+ recognition, so the GPU CNNs (cnn2a/b, still RUNNING at 20:22 UTC) are the main hope.
  Plan: pool them with the committee as the prior for pseudo.py, train a stronger next-gen CNN on more pseudo-labels, and use the new matrix in evaluate_held.py.
- Matrix retrained with cnn2a-prior pseudo battles (out/hyb/gnh_ens_M / gall_ens_M): held 0.8762 → 0.8755, negligible.
