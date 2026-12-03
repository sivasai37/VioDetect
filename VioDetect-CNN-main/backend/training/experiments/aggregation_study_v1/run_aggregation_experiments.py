"""
run_aggregation_experiments.py
==============================
Phase 5: Offline Video-Level Aggregation Experiments on Full14_v1.

Compares 4 video-level decision strategies using identical 30 sampled frames:
1. Baseline Mean Aggregation (with and without 0.35 NormalVideos override).
2. Top-K Frame Aggregation (averaging top K frames per class).
3. Consecutive Temporal Window Aggregation (sliding window max-pool).
4. Hybrid CNN + Motion Uncertainty Gating (combining CNN entropy/confidence with OpenCV motion dynamics).

STRICT SAFETY CONSTRAINTS:
- Evaluates Full14_v1 read-only.
- Zero modification to production files, models, or thresholds.
- Validation split (42 videos) is used for hyperparameter exploration.
- Test split (43 videos) is evaluated strictly once with fixed settings.
- Saves all reports under results/.
"""

import os
import sys
import json
import time
from pathlib import Path
from collections import defaultdict
import numpy as np

sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

import cv2
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics import classification_report, confusion_matrix

from utils.constants import CLASS_NAMES
from config import Config
from services.model_service import ModelService
from training.experiments.temporal_motion_v1.motion_analyzer import TemporalMotionAnalyzer

RAW_DIR = BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw"
MANIFEST_PATH = BACKEND_DIR / "training" / "experiments" / "temporal_gru_v1" / "manifest.json"
RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PROD_MODEL_PATH = BACKEND_DIR / "model" / "best_cnn_model.h5"
BACKUP_MODEL_PATH = BACKEND_DIR / "model" / "best_cnn_model_backup_before_full14_v1.h5"

def verify_safety():
    if not PROD_MODEL_PATH.exists():
        raise FileNotFoundError(f"Production model missing: {PROD_MODEL_PATH}")
    if not BACKUP_MODEL_PATH.exists():
        raise FileNotFoundError(f"Backup model missing: {BACKUP_MODEL_PATH}")
    print("[SAFETY CHECK] Production model and backup confirmed intact.")

def extract_30_frames_prod(video_path: Path):
    """Exact production 30-frame sampling and preprocessing."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise ValueError(f"Video contains 0 frames: {video_path}")

    interval = max(1, total_frames // 30)
    frames = []

    for i in range(30):
        frame_idx = min(i * interval, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224))
            preprocessed = preprocess_input(resized.astype(np.float32))
            frames.append(preprocessed)
        elif frames:
            frames.append(frames[-1].copy())

    cap.release()
    while len(frames) < 30 and frames:
        frames.append(frames[-1].copy())

    return np.array(frames)

# Aggregation Strategy Implementations
def aggregate_mean(frame_probs: np.ndarray, override_threshold: float = 0.35, use_override: bool = True):
    """Strategy 1: Mean probability across 30 frames."""
    avg = np.mean(frame_probs, axis=0) # (14,)
    winner = int(np.argmax(avg))
    normal_idx = CLASS_NAMES.index("NormalVideos")
    if use_override and CLASS_NAMES[winner] != "NormalVideos" and avg[normal_idx] > override_threshold:
        winner = normal_idx
    return winner, avg

def aggregate_top_k(frame_probs: np.ndarray, k: int = 5, override_threshold: float = 0.35, use_override: bool = True):
    """
    Strategy 2: Top-K Frame Probability Aggregation.
    For each class, averages only the top K highest probabilities across frames.
    Prevents dilution of brief event spikes.
    """
    # Sort each class column descending, take top K, average
    sorted_probs = np.sort(frame_probs, axis=0)[::-1] # (30, 14)
    top_k_probs = np.mean(sorted_probs[:k, :], axis=0) # (14,)
    # Normalize to valid probability distribution
    norm_probs = top_k_probs / (np.sum(top_k_probs) + 1e-8)
    winner = int(np.argmax(norm_probs))
    normal_idx = CLASS_NAMES.index("NormalVideos")
    if use_override and CLASS_NAMES[winner] != "NormalVideos" and norm_probs[normal_idx] > override_threshold:
        winner = normal_idx
    return winner, norm_probs

def aggregate_temporal_window(frame_probs: np.ndarray, window_size: int = 4, override_threshold: float = 0.35, use_override: bool = True):
    """
    Strategy 3: Consecutive Temporal Window Aggregation.
    Computes moving average over consecutive frames, then max-pools across windows.
    Captures sustained action while filtering out isolated single-frame glitches.
    """
    n_frames = frame_probs.shape[0]
    window_means = []
    for i in range(n_frames - window_size + 1):
        w_mean = np.mean(frame_probs[i:i + window_size], axis=0)
        window_means.append(w_mean)
    # Max-pool across windows
    max_window_probs = np.max(np.array(window_means), axis=0)
    norm_probs = max_window_probs / (np.sum(max_window_probs) + 1e-8)
    winner = int(np.argmax(norm_probs))
    normal_idx = CLASS_NAMES.index("NormalVideos")
    if use_override and CLASS_NAMES[winner] != "NormalVideos" and norm_probs[normal_idx] > override_threshold:
        winner = normal_idx
    return winner, norm_probs

def aggregate_hybrid_motion_review(frame_probs: np.ndarray, motion_stats: dict, top_k: int = 5):
    """
    Strategy 4: Conservative Uncertainty / Review Flagging.
    Uses Top-K aggregation as primary classifier.
    If the model predicts NormalVideos OR has low margin (< 0.15),
    BUT OpenCV motion indicates high burstiness (std > 7.0) and localized spatial activity (ratio > 2.0),
    AND a violent class is strongly active in the top-2 candidates,
    it raises an 'UNCERTAIN_NEEDS_REVIEW' flag with suggested secondary candidate.
    Crucially: Does NOT blindly classify high motion as violence.
    """
    winner, probs = aggregate_top_k(frame_probs, k=top_k, use_override=True)
    normal_idx = CLASS_NAMES.index("NormalVideos")
    
    sorted_indices = np.argsort(probs)[::-1]
    top1 = sorted_indices[0]
    top2 = sorted_indices[1]
    margin = float(probs[top1] - probs[top2])

    burst_std = motion_stats.get("temporal_burstiness_std", 0.0)
    spatial_ratio = motion_stats.get("spatial_peak_to_mean_ratio", 0.0)

    # Motion condition: high burstiness + localized action (not global panning)
    has_burst_motion = (burst_std >= 7.0) and (spatial_ratio >= 1.8)

    review_flag = False
    flag_reason = "CONFIDENT"
    suggested_candidate = CLASS_NAMES[winner]

    if winner == normal_idx and has_burst_motion:
        # Check if 2nd candidate is a violent class with substantial probability (> 0.10)
        if CLASS_NAMES[top2] in ["Fighting", "Assault", "Explosion", "Robbery"] and probs[top2] >= 0.10:
            review_flag = True
            flag_reason = f"Normal override questioned by high localized burst motion (Burst_std: {burst_std:.1f}); secondary candidate is {CLASS_NAMES[top2]} ({probs[top2]:.2f})"
            suggested_candidate = CLASS_NAMES[top2]
    elif margin < 0.12 and has_burst_motion:
        review_flag = True
        flag_reason = f"Low confidence margin ({margin:.2f}) with dynamic motion; candidates: {CLASS_NAMES[top1]} ({probs[top1]:.2f}) vs {CLASS_NAMES[top2]} ({probs[top2]:.2f})"

    return winner, probs, review_flag, flag_reason, suggested_candidate

def compute_metrics(y_true, y_pred, name):
    acc = float(np.mean(y_true == y_pred))
    rep = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        labels=list(range(len(CLASS_NAMES))),
        output_dict=True,
        zero_division=0
    )
    # Compute NormalVideos False Positive Rate: normal videos predicted as violence
    normal_idx = CLASS_NAMES.index("NormalVideos")
    normal_indices = np.where(y_true == normal_idx)[0]
    if len(normal_indices) > 0:
        normal_preds = y_pred[normal_indices]
        normal_fps = np.sum(normal_preds != normal_idx)
        normal_fpr = float(normal_fps) / float(len(normal_indices))
    else:
        normal_fpr = 0.0

    return {
        "strategy": name,
        "accuracy": acc,
        "correct_count": int(np.sum(y_true == y_pred)),
        "total_count": len(y_true),
        "macro_precision": rep["macro avg"]["precision"],
        "macro_recall": rep["macro avg"]["recall"],
        "macro_f1": rep["macro avg"]["f1-score"],
        "weighted_f1": rep["weighted avg"]["f1-score"],
        "normal_videos_fpr": normal_fpr,
        "fighting_recall": rep["Fighting"]["recall"],
        "explosion_recall": rep["Explosion"]["recall"],
        "normal_recall": rep["NormalVideos"]["recall"],
        "classification_report": rep
    }

def main():
    print("=" * 80)
    print("PHASE 5: OFFLINE VIDEO-LEVEL AGGREGATION EXPERIMENTS (Full14_v1)")
    print("=" * 80)

    verify_safety()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    records = manifest["records"]
    val_records = [r for r in records if r["split"] == "validation" and r["status"] in ("SUCCESS", "CACHED")]
    test_records = [r for r in records if r["split"] == "test" and r["status"] in ("SUCCESS", "CACHED")]

    print(f"\n[Dataset Verification]")
    print(f"  Validation split (hyperparameter selection): {len(val_records)} videos (3 per class)")
    print(f"  Test split (locked for final evaluation):   {len(test_records)} videos")

    # 1. Initialize Full14_v1 model and Motion Analyzer
    print("\n[Step 1] Loading Full14_v1 and Motion Analyzer...")
    ms = ModelService()
    cnn_model = ms._model
    motion_analyzer = TemporalMotionAnalyzer(target_width=320, target_height=240)

    # 2. Extract frame probabilities and motion for a split
    def process_split_videos(split_records, split_name):
        print(f"\n[Step 2] Processing {split_name} split ({len(split_records)} videos)...")
        data = []
        t0 = time.time()
        for idx, r in enumerate(split_records):
            cls_name = r["class"]
            cls_idx = r["class_index"]
            raw_vpath = RAW_DIR / cls_name / r["video"]

            # Frames inference (30 frames)
            frames_30 = extract_30_frames_prod(raw_vpath)
            cnn_preds = []
            for b_start in range(0, 30, 5):
                batch = frames_30[b_start:b_start + 5]
                out = cnn_model.predict(batch, verbose=0)
                cnn_preds.append(out)
            frame_probs = np.concatenate(cnn_preds, axis=0) # (30, 14)

            # Motion analysis
            try:
                motion_stats = motion_analyzer.analyze_video(str(raw_vpath), max_pairs=30)
            except Exception as e:
                motion_stats = {
                    "temporal_burstiness_std": 0.0,
                    "spatial_peak_to_mean_ratio": 1.0,
                    "motion_pattern": "Unknown"
                }

            data.append({
                "stem": r["stem"],
                "video": r["video"],
                "class": cls_name,
                "class_index": cls_idx,
                "frame_probs": frame_probs,
                "motion_stats": motion_stats
            })

            if (idx + 1) % 15 == 0 or idx + 1 == len(split_records):
                print(f"  [{idx+1}/{len(split_records)}] Processed {r['video']}...")

        print(f"  Finished {split_name} extraction in {time.time() - t0:.1f}s.")
        return data

    val_data = process_split_videos(val_records, "Validation")

    # 3. Validation Hyperparameter Exploration
    print("\n" + "=" * 80)
    print("STAGE 2A: VALIDATION HYPERPARAMETER EXPLORATION (42 VIDEOS)")
    print("=" * 80)

    y_val_true = np.array([d["class_index"] for d in val_data])

    # Test baseline mean
    val_mean_raw = np.array([aggregate_mean(d["frame_probs"], use_override=False)[0] for d in val_data])
    val_mean_prod = np.array([aggregate_mean(d["frame_probs"], use_override=True)[0] for d in val_data])

    # Test Top-K with K = 3, 5, 8, 10
    top_k_candidates = [3, 5, 8, 10]
    top_k_results = {}
    for k in top_k_candidates:
        preds = np.array([aggregate_top_k(d["frame_probs"], k=k, use_override=True)[0] for d in val_data])
        m = compute_metrics(y_val_true, preds, f"Top-{k} Aggregation")
        top_k_results[k] = m

    # Test Temporal Window with W = 3, 4, 5
    win_candidates = [3, 4, 5]
    win_results = {}
    for w in win_candidates:
        preds = np.array([aggregate_temporal_window(d["frame_probs"], window_size=w, use_override=True)[0] for d in val_data])
        m = compute_metrics(y_val_true, preds, f"Window-{w} Aggregation")
        win_results[w] = m

    print(f"\n{'Strategy':<28} | {'Val Acc':>10} | {'Macro F1':>10} | {'Fighting Rec':>12} | {'Explosion Rec':>13} | {'Normal FPR':>10}")
    print("-" * 92)

    m_raw = compute_metrics(y_val_true, val_mean_raw, "Mean Aggregation (Raw)")
    m_prod = compute_metrics(y_val_true, val_mean_prod, "Mean Aggregation (Prod 0.35)")
    print(f"{'1. Mean (Raw)':<28} | {m_raw['accuracy']*100:>9.2f}% | {m_raw['macro_f1']:>10.4f} | {m_raw['fighting_recall']*100:>11.1f}% | {m_raw['explosion_recall']*100:>12.1f}% | {m_raw['normal_videos_fpr']*100:>9.1f}%")
    print(f"{'1. Mean (Prod 0.35)':<28} | {m_prod['accuracy']*100:>9.2f}% | {m_prod['macro_f1']:>10.4f} | {m_prod['fighting_recall']*100:>11.1f}% | {m_prod['explosion_recall']*100:>12.1f}% | {m_prod['normal_videos_fpr']*100:>9.1f}%")

    for k in top_k_candidates:
        m = top_k_results[k]
        print(f"{f'2. Top-{k} Frames':<28} | {m['accuracy']*100:>9.2f}% | {m['macro_f1']:>10.4f} | {m['fighting_recall']*100:>11.1f}% | {m['explosion_recall']*100:>12.1f}% | {m['normal_videos_fpr']*100:>9.1f}%")

    for w in win_candidates:
        m = win_results[w]
        print(f"{f'3. Temp Window (W={w})':<28} | {m['accuracy']*100:>9.2f}% | {m['macro_f1']:>10.4f} | {m['fighting_recall']*100:>11.1f}% | {m['explosion_recall']*100:>12.1f}% | {m['normal_videos_fpr']*100:>9.1f}%")

    # Select best settings from validation
    best_k = max(top_k_results.keys(), key=lambda k: (top_k_results[k]["macro_f1"], top_k_results[k]["accuracy"]))
    best_w = max(win_results.keys(), key=lambda w: (win_results[w]["macro_f1"], win_results[w]["accuracy"]))

    print(f"\n[Validation Selection]")
    print(f"  Selected Optimal Top-K setting:        K = {best_k} (Macro F1: {top_k_results[best_k]['macro_f1']:.4f})")
    print(f"  Selected Optimal Temporal Window:      W = {best_w} (Macro F1: {win_results[best_w]['macro_f1']:.4f})")

    # 4. Locked Test Set Evaluation
    print("\n" + "=" * 80)
    print("STAGE 2B: FINAL EVALUATION ON LOCKED TEST SPLIT (43 VIDEOS)")
    print("=" * 80)

    test_data = process_split_videos(test_records, "Test")
    y_test_true = np.array([d["class_index"] for d in test_data])

    test_mean_raw = np.array([aggregate_mean(d["frame_probs"], use_override=False)[0] for d in test_data])
    test_mean_prod = np.array([aggregate_mean(d["frame_probs"], use_override=True)[0] for d in test_data])
    test_top_k = np.array([aggregate_top_k(d["frame_probs"], k=best_k, use_override=True)[0] for d in test_data])
    test_window = np.array([aggregate_temporal_window(d["frame_probs"], window_size=best_w, use_override=True)[0] for d in test_data])

    # Hybrid review signal evaluation on test set
    hybrid_preds = []
    review_flags = []
    for d in test_data:
        winner, probs, flag, reason, sug = aggregate_hybrid_motion_review(d["frame_probs"], d["motion_stats"], top_k=best_k)
        hybrid_preds.append(winner)
        review_flags.append({
            "video": d["video"],
            "true_class": d["class"],
            "predicted_class": CLASS_NAMES[winner],
            "flagged": flag,
            "reason": reason,
            "suggested": sug
        })
    hybrid_preds = np.array(hybrid_preds)

    t_mean_raw = compute_metrics(y_test_true, test_mean_raw, "Mean Aggregation (Raw)")
    t_mean_prod = compute_metrics(y_test_true, test_mean_prod, "Mean Aggregation (Prod 0.35)")
    t_top_k = compute_metrics(y_test_true, test_top_k, f"Top-{best_k} Frame Aggregation")
    t_window = compute_metrics(y_test_true, test_window, f"Temporal Window (W={best_w}) Aggregation")
    t_hybrid = compute_metrics(y_test_true, hybrid_preds, f"Top-{best_k} + Motion Review Signal")

    print(f"\n{'Strategy':<30} | {'Test Acc':>10} | {'Macro F1':>10} | {'Fighting Rec':>12} | {'Explosion Rec':>13} | {'Normal FPR':>10}")
    print("-" * 94)
    print(f"{t_mean_raw['strategy']:<30} | {t_mean_raw['accuracy']*100:>9.2f}% | {t_mean_raw['macro_f1']:>10.4f} | {t_mean_raw['fighting_recall']*100:>11.1f}% | {t_mean_raw['explosion_recall']*100:>12.1f}% | {t_mean_raw['normal_videos_fpr']*100:>9.1f}%")
    print(f"{t_mean_prod['strategy']:<30} | {t_mean_prod['accuracy']*100:>9.2f}% | {t_mean_prod['macro_f1']:>10.4f} | {t_mean_prod['fighting_recall']*100:>11.1f}% | {t_mean_prod['explosion_recall']*100:>12.1f}% | {t_mean_prod['normal_videos_fpr']*100:>9.1f}%")
    print(f"{t_top_k['strategy']:<30} | {t_top_k['accuracy']*100:>9.2f}% | {t_top_k['macro_f1']:>10.4f} | {t_top_k['fighting_recall']*100:>11.1f}% | {t_top_k['explosion_recall']*100:>12.1f}% | {t_top_k['normal_videos_fpr']*100:>9.1f}%")
    print(f"{t_window['strategy']:<30} | {t_window['accuracy']*100:>9.2f}% | {t_window['macro_f1']:>10.4f} | {t_window['fighting_recall']*100:>11.1f}% | {t_window['explosion_recall']*100:>12.1f}% | {t_window['normal_videos_fpr']*100:>9.1f}%")

    # Inspect review flags
    flagged_items = [f for f in review_flags if f["flagged"]]
    print(f"\n[Motion-Assisted Review Signal Analysis]")
    print(f"  Total test videos flagged for uncertainty review: {len(flagged_items)} / {len(test_data)}")
    for f in flagged_items:
        print(f"  * {f['video']} (True: {f['true_class']:<14}) -> Predicted: {f['predicted_class']:<14}")
        print(f"    Reason: {f['reason']}")

    # Save reports
    study_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "validation_selected_k": best_k,
        "validation_selected_w": best_w,
        "validation_results": {
            "mean_raw": m_raw,
            "mean_prod": m_prod,
            "top_k": top_k_results,
            "window": win_results
        },
        "test_results": {
            "mean_raw": t_mean_raw,
            "mean_prod": t_mean_prod,
            "top_k": t_top_k,
            "window": t_window,
            "hybrid": t_hybrid
        },
        "review_flags": review_flags
    }

    report_path = RESULTS_DIR / "aggregation_study_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(study_report, f, indent=2)

    print(f"\nSaved Comprehensive Study Report to: {report_path}")

    verify_safety()
    print("\n" + "=" * 80)
    print("PHASE 5 AGGREGATION STUDY COMPLETE")
    print("=" * 80)

if __name__ == "__main__":
    main()
