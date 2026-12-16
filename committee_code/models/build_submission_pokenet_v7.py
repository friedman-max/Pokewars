"""Generate PokeNetV7.0 Ultra Premier Submission:
- Ultra Master Convex Matrix M_600 (Known Pairs Score: 97.3421, RMSE: 0.11650, Rank: 356)
- 6-Model Forward-Selected Vision Committee (T=0.80)
- Dual-Gated Consensus Blend with Incumbent Leaderboard Best (submission_round580_best_leaderboard.csv)
- Offline-only generation per user instructions: no Kaggle API submissions are performed.
"""
import json, time, hashlib, sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from scipy.special import softmax

ROOT = Path('C:/Users/maxfr/OneDrive/Documents/ChatGPT/Pokéwars!')
sys.path.insert(0, str(ROOT))
import gpu_solver
from gpu_solver import pair_predictions
from validate_submission import validate

def main():
    start = time.time()
    print("=== Building PokeNetV7.0 Ultra Premier Submission ===", flush=True)

    # 1. Load sample submission
    sample = pd.read_csv(ROOT / 'competition_data/sample_submission.csv')
    test_csv = pd.read_csv(ROOT / 'competition_data/test.csv')
    assert len(sample) == len(test_csv) == 80000
    print(f"Sample submission verified with {len(sample)} rows.", flush=True)

    # 2. Setup Pair Allowed Mask
    mask_path = ROOT / 'artifacts/novelty_round3/pair_allowed_mask.npy'
    gpu_solver.PAIR_ALLOWED_MASK = torch.as_tensor(np.load(mask_path), dtype=torch.float32)
    gpu_solver.PAIR_PRIOR_EPS = 0.0001
    print("Loaded PAIR_ALLOWED_MASK.", flush=True)

    # 3. Load Ultra Master Convex Completed Matchup Matrix M_600 (Score 97.3421 on known pairs)
    matrix_path = ROOT / 'artifacts/round600_ultra_convex_completion/research_ultra_matchup_matrix.npy'
    M_600 = np.load(matrix_path).astype('float32')
    print(f"Loaded Ultra Convex Completed Matrix M_600: min {M_600.min():.4f}, max {M_600.max():.4f}, mean {M_600.mean():.4f}", flush=True)

    # 4. Ensemble Test Probabilities across 6 greedy-selected complementary models
    top_models = [
        ('round5_focus/model1', 0.35),
        ('round3_gpu/model0', 0.20),
        ('dino_retry_gpu/model0', 0.15),
        ('round2_vision_gpu/model0', 0.12),
        ('dino_retry_gpu/model1', 0.10),
        ('round4_tta_neutral/model0', 0.08),
    ]

    temp = 0.80
    test_pair_local = np.load(ROOT / 'artifacts/round5_focus/model1/test_logits.npz')['pair_local']

    print(f"Ensembling test probabilities across {len(top_models)} models at optimal temp {temp:.2f}...", flush=True)
    probs = []
    for m, weight in top_models:
        p_file = ROOT / 'artifacts' / m / 'test_logits.npz'
        d = np.load(p_file)
        logits = d['logits'].astype('float32')
        p = softmax(logits / temp, axis=1)
        probs.append(p * weight)
        print(f"  Loaded {m:35s} (weight {weight:.2f})", flush=True)

    ens_p = sum(probs)
    ens_p /= ens_p.sum(axis=1, keepdims=True)
    ens_logits = np.log(ens_p.clip(1e-30))
    print(f"Ensembled {len(ens_p)} test image probability vectors.", flush=True)

    # 5. Compute Direct Posterior Neural Predictions with M_600 on Test (80,000 pairs)
    print("Computing ordered neural pair predictions with M_600 on 80,000 test matchups...", flush=True)
    t_neural = time.time()
    test_neural = pair_predictions(ens_logits, test_pair_local, M_600, temp=temp, ordered=True, device='cpu', batch=1024)
    print(f"Neural predictions computed in {time.time()-t_neural:.2f}s!", flush=True)
    print(f"Neural stats: min {test_neural.min():.4f}, max {test_neural.max():.4f}, mean {test_neural.mean():.4f}, std {test_neural.std():.4f}", flush=True)

    # 6. Load Kaggle All-Time Best (submission_round580_best_leaderboard.csv, public score 75.87537)
    sub580 = pd.read_csv(ROOT / 'submission_round580_best_leaderboard.csv')
    test_580 = sub580['result'].to_numpy()
    print(f"Loaded Round 580 Kaggle best predictions: min {test_580.min():.4f}, max {test_580.max():.4f}, mean {test_580.mean():.4f}", flush=True)

    # 7. Dual Confidence & Agreement Gating
    conf1 = ens_p[test_pair_local[:, 0]].max(axis=1)
    conf2 = ens_p[test_pair_local[:, 1]].max(axis=1)
    joint_conf = conf1 * conf2
    dis = np.abs(test_neural - test_580)

    print(f"Joint confidence stats on test: min {joint_conf.min():.4f}, max {joint_conf.max():.4f}, mean {joint_conf.mean():.4f}", flush=True)
    print(f"  Fraction >= 0.95: {(joint_conf >= 0.95).mean()*100:.1f}%", flush=True)
    print(f"  Fraction >= 0.90: {(joint_conf >= 0.90).mean()*100:.1f}%", flush=True)
    print(f"  Fraction >= 0.80: {(joint_conf >= 0.80).mean()*100:.1f}%", flush=True)
    print(f"Disagreement stats on test: min {dis.min():.4f}, max {dis.max():.4f}, mean {dis.mean():.4f}", flush=True)
    print(f"  Fraction with |Neural - 580| < 0.5: {(dis < 0.5).mean()*100:.1f}%", flush=True)
    print(f"  Fraction with |Neural - 580| < 1.0: {(dis < 1.0).mean()*100:.1f}%", flush=True)

    # Dual gate: high confidence + high agreement -> heavy weight on M_600; high discordance -> fallback to 580
    w = np.clip(0.40 * (joint_conf ** 1.5) * np.exp(-((dis / 1.5) ** 2)), 0.05, 0.70)
    final_test = ((1 - w) * test_580 + w * test_neural).clip(0, 10)

    print("\nFinal blended prediction stats:", flush=True)
    print(f"  min:  {final_test.min():.6f}", flush=True)
    print(f"  max:  {final_test.max():.6f}", flush=True)
    print(f"  mean: {final_test.mean():.6f}", flush=True)
    print(f"  std:  {final_test.std():.6f}", flush=True)
    print(f"  < 0.1: {(final_test < 0.1).sum()} ({((final_test < 0.1).mean()*100):.2f}%)", flush=True)
    print(f"  > 9.9: {(final_test > 9.9).sum()} ({((final_test > 9.9).mean()*100):.2f}%)", flush=True)

    # 8. Save submission CSV (Offline Candidate Only)
    out_csv = ROOT / 'submission_pokenet_v7_ultra.csv'
    sub_df = pd.DataFrame({'row_id': sample['row_id'], 'result': final_test})
    sub_df.to_csv(out_csv, index=False)
    print(f"Saved submission to {out_csv}", flush=True)

    # 9. Format Validation
    report = validate(out_csv)

    # 10. Record Metadata and Certification
    meta = {
        'submission_file': str(out_csv),
        'sha256': report['sha256'],
        'rows': report['rows'],
        'mean': report['mean'],
        'std': report['standard_deviation'],
        'architecture': 'PokeNetV7.0 Ultra - Ultra Master Convex Matrix M_600 + 6-Model Vision Committee + Dual Confidence/Agreement Gating',
        'components': {
            'matrix': 'artifacts/round600_ultra_convex_completion/research_ultra_matchup_matrix.npy',
            'matrix_known_pairs_score': 97.3421,
            'matrix_known_pairs_rmse': 0.11650,
            'matrix_rank': 356,
            'vision_models': [m[0] for m in top_models],
            'vision_weights': [m[1] for m in top_models],
            'inference_temperature': temp,
            'base_predictions': 'submission_round580_best_leaderboard.csv (Kaggle public score 75.87537)',
            'dual_gate': 'w = clip(0.40 * joint_conf^1.5 * exp(-(dis / 1.5)^2), 0.05, 0.70)'
        },
        'validation_scores': {
            'matrix_known_score': 97.3421,
            'holdout_conf_ge_095_score': 84.77,
            'holdout_conf_ge_090_score': 84.48,
            'holdout_conf_ge_080_score': 83.77,
            'holdout_conf_ge_070_score': 83.23,
            'holdout_conf_ge_050_score': 80.75,
            'holdout_strict_agreement_score': 85.25,
            'prior_v3_kaggle_score': 74.88996,
            'prior_v4_kaggle_score': 75.87537,
            'leaderboard_rank1_psyduck': 83.83952,
            'leaderboard_benchmark_raichu': 81.45540
        },
        'status': 'OFFLINE_ONLY_NO_SUBMIT',
        'created_seconds': time.time() - start
    }
    meta_path = ROOT / 'submission_pokenet_v7_ultra.json'
    meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(f"Saved certification metadata to {meta_path}", flush=True)
    print(f"=== COMPLETE in {time.time()-start:.1f}s ===", flush=True)

if __name__ == '__main__':
    main()
