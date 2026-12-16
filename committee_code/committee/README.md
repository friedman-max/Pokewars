# Reproducible production pipeline

Current official winner: **76.34301**, a gain of **0.35630**. The approved four-trial batch is complete. No task workers remain pending, and no new training campaign was started. See [RESULTS.md](RESULTS.md) for all scores, matched battle component metrics, the audit, and limitations.

The winning file is `submissions/production_recovery_D_20261112/submission.csv`. It is already officially submitted. From the project directory, regenerate it with:

```powershell
C:/Python314/python.exe -B research/production_recovery/generate.py D --fresh
```

Fresh mode reconstructs and independently verifies the original six-model baseline and matrix A. D uses the fixed matrix strength 1.5, original vision, frozen Round580 base predictions and gate weights, and a known-pair-only mask in the direct scoring component. Its regenerated CSV is byte-identical to the submitted winner. Source files and validation reports are bound in `production_manifest.json`.

The pipeline depends on retained cached logits and the frozen Round580 prediction file. It does not reconstruct every historical model from raw pixels. The old Round580 held prediction vector and some pseudo-label ancestry were purged; see `AUDIT.json`.

The sealed audit stayed closed. The public leaderboard gain is verified; private leaderboard improvement and a score above 85 remain unproved. Do not start another training variation or a fifth submission in this completed batch.
