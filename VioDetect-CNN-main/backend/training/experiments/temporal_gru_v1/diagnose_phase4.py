"""
diagnose_phase4.py
==================
Phase 4: Comparative Diagnostic Evaluation
Compares the trained Temporal GRU candidate against the production Full14_v1 CNN
on the exact same 43 held-out test videos.

STRICT CONSTRAINTS:
- Held-out test videos only (43 videos).
- No model training, fine-tuning, or threshold modification.
- Evaluates at the video level using identical ground truth labels.
- Preserves all existing reports and model files.
- Outputs saved exclusively to:
  backend/training/experiments/temporal_gru_v1/results/phase4_diagnostic/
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

RAW_DIR = BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw"
MANIFEST_PATH = SCRIPT_DIR / "manifest.json"
RESULTS_DIR = SCRIPT_DIR / "results"
GRU_MODEL_PATH = RESULTS_DIR / "best_temporal_gru_model.keras"
PROD_MODEL_PATH = BACKEND_DIR / "model" / "best_cnn_model.h5"
BACKUP_MODEL_PATH = BACKEND_DIR / "model" / "best_cnn_model_backup_before_full14_v1.h5"

DIAG_OUT_DIR = RESULTS_DIR / "phase4_diagnostic"
DIAG_OUT_DIR.mkdir(parents=True, exist_ok=True)

REPORT_JSON_PATH = DIAG_OUT_DIR / "comparative_evaluation_report.json"
DETAILED_PREDICTIONS_PATH = DIAG_OUT_DIR / "per_video_predictions.json"

def verify_safety():
    if not PROD_MODEL_PATH.exists():
        raise FileNotFoundError(f"Production model missing: {PROD_MODEL_PATH}")
    if not BACKUP_MODEL_PATH.exists():
        raise FileNotFoundError(f"Backup model missing: {BACKUP_MODEL_PATH}")
    if not GRU_MODEL_PATH.exists():
        raise FileNotFoundError(f"GRU model missing: {GRU_MODEL_PATH}")
    print("[SAFETY CHECK] Production model, backup, and GRU model confirmed intact.")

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

def main():
    print("=" * 80)
    print("PHASE 4: COMPARATIVE DIAGNOSTIC EVALUATION (temporal_gru_v1 vs Full14_v1)")
    print("=" * 80)

    verify_safety()

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    test_records = [r for r in manifest["records"] if r["split"] == "test" and r["status"] in ("SUCCESS", "CACHED")]
    print(f"\n[Step 1] Loaded {len(test_records)} held-out test videos from manifest.")
    if len(test_records) != 43:
        raise ValueError(f"Expected 43 test records, found {len(test_records)}")

    # 1. Load models
    print("\n[Step 2] Loading Models...")
    print(f"  Loading GRU candidate: {GRU_MODEL_PATH}")
    gru_model = tf.keras.models.load_model(str(GRU_MODEL_PATH))

    print(f"  Loading Full14_v1 production model: {PROD_MODEL_PATH}")
    from services.model_service import ModelService
    ms = ModelService()
    cnn_model = ms._model

    # 2. Run evaluations
    print("\n[Step 3] Running Comparative Inference on 43 Test Videos...")
    y_true = []
    video_stems = []
    classes = []

    gru_probs = []
    cnn_avg_probs = []
    cnn_raw_preds = []
    cnn_override_preds = []

    per_video_records = []
    normal_idx = CLASS_NAMES.index("NormalVideos")

    start_time = time.time()
    for idx, r in enumerate(test_records):
        stem = r["stem"]
        cls_name = r["class"]
        cls_idx = r["class_index"]
        raw_vpath = RAW_DIR / cls_name / r["video"]
        feat_path = SCRIPT_DIR / r["output_path"]

        y_true.append(cls_idx)
        video_stems.append(stem)
        classes.append(cls_name)

        # GRU prediction (from cached 30x2048 sequence)
        feats_30_2048 = np.load(feat_path) # (30, 2048)
        feats_batched = np.expand_dims(feats_30_2048, axis=0) # (1, 30, 2048)
        gru_prob = gru_model.predict(feats_batched, verbose=0)[0]
        gru_probs.append(gru_prob)
        gru_pred = int(np.argmax(gru_prob))

        # Full14_v1 prediction (extracting frames and running production model)
        frames_30 = extract_30_frames_prod(raw_vpath) # (30, 224, 224, 3)
        # Predict in small batches of 5 frames
        cnn_preds_list = []
        for b_start in range(0, 30, 5):
            batch = frames_30[b_start:b_start + 5]
            out = cnn_model.predict(batch, verbose=0)
            cnn_preds_list.append(out)
        cnn_frame_probs = np.concatenate(cnn_preds_list, axis=0) # (30, 14)
        cnn_avg_prob = np.mean(cnn_frame_probs, axis=0) # (14,)
        cnn_avg_probs.append(cnn_avg_prob)

        cnn_raw_pred = int(np.argmax(cnn_avg_prob))
        cnn_raw_preds.append(cnn_raw_pred)

        # Production 0.35 NormalVideos override
        cnn_override_pred = cnn_raw_pred
        if CLASS_NAMES[cnn_raw_pred] != "NormalVideos" and cnn_avg_prob[normal_idx] > Config.NORMAL_VIDEO_THRESHOLD_VIDEO:
            cnn_override_pred = normal_idx
        cnn_override_preds.append(cnn_override_pred)

        rec = {
            "stem": stem,
            "video": r["video"],
            "ground_truth_class": cls_name,
            "ground_truth_index": cls_idx,
            "gru": {
                "predicted_index": gru_pred,
                "predicted_class": CLASS_NAMES[gru_pred],
                "confidence": float(gru_prob[gru_pred]),
                "fighting_prob": float(gru_prob[CLASS_NAMES.index("Fighting")]),
                "explosion_prob": float(gru_prob[CLASS_NAMES.index("Explosion")]),
                "normal_prob": float(gru_prob[normal_idx]),
                "is_correct": bool(gru_pred == cls_idx)
            },
            "cnn_raw": {
                "predicted_index": cnn_raw_pred,
                "predicted_class": CLASS_NAMES[cnn_raw_pred],
                "confidence": float(cnn_avg_prob[cnn_raw_pred]),
                "fighting_prob": float(cnn_avg_prob[CLASS_NAMES.index("Fighting")]),
                "explosion_prob": float(cnn_avg_prob[CLASS_NAMES.index("Explosion")]),
                "normal_prob": float(cnn_avg_prob[normal_idx]),
                "is_correct": bool(cnn_raw_pred == cls_idx)
            },
            "cnn_production_override": {
                "predicted_index": cnn_override_pred,
                "predicted_class": CLASS_NAMES[cnn_override_pred],
                "confidence": float(cnn_avg_prob[cnn_override_pred]),
                "is_correct": bool(cnn_override_pred == cls_idx)
            }
        }
        per_video_records.append(rec)

        if (idx + 1) % 10 == 0 or idx + 1 == len(test_records):
            print(f"  Processed {idx+1}/{len(test_records)} videos...")

    total_time = time.time() - start_time
    print(f"Inference completed in {total_time:.1f}s.")

    y_true = np.array(y_true, dtype=np.int32)
    gru_preds = np.argmax(np.array(gru_probs), axis=1)
    cnn_raw_preds = np.array(cnn_raw_preds, dtype=np.int32)
    cnn_override_preds = np.array(cnn_override_preds, dtype=np.int32)

    # 3. Compute Metrics
    def compute_suite(y_pred, name):
        acc = float(np.mean(y_pred == y_true))
        rep = classification_report(
            y_true,
            y_pred,
            target_names=CLASS_NAMES,
            labels=list(range(len(CLASS_NAMES))),
            output_dict=True,
            zero_division=0
        )
        cm = confusion_matrix(y_true, y_pred, labels=list(range(len(CLASS_NAMES))))
        return {
            "name": name,
            "accuracy": acc,
            "correct_count": int(np.sum(y_pred == y_true)),
            "total_count": len(y_true),
            "macro_precision": rep["macro avg"]["precision"],
            "macro_recall": rep["macro avg"]["recall"],
            "macro_f1": rep["macro avg"]["f1-score"],
            "weighted_precision": rep["weighted avg"]["precision"],
            "weighted_recall": rep["weighted avg"]["recall"],
            "weighted_f1": rep["weighted avg"]["f1-score"],
            "classification_report": rep,
            "confusion_matrix": cm.tolist()
        }

    gru_metrics = compute_suite(gru_preds, "Temporal GRU v1 (Candidate)")
    cnn_raw_metrics = compute_suite(cnn_raw_preds, "Full14_v1 CNN (Raw Frame-Average)")
    cnn_override_metrics = compute_suite(cnn_override_preds, "Full14_v1 CNN (Production with 0.35 NormalVideos Override)")

    # 4. Print Summary Comparison Table
    print("\n" + "=" * 80)
    print("COMPARATIVE SUMMARY ON 43 UNSEEN TEST VIDEOS")
    print("=" * 80)
    print(f"{'Metric':<25} | {'Temporal GRU v1':>16} | {'Full14_v1 (Raw)':>16} | {'Full14_v1 (Prod)':>16}")
    print("-" * 80)
    print(f"{'Accuracy':<25} | {gru_metrics['accuracy']*100:>15.2f}% | {cnn_raw_metrics['accuracy']*100:>15.2f}% | {cnn_override_metrics['accuracy']*100:>15.2f}%")
    print(f"{'Correct / Total':<25} | {gru_metrics['correct_count']:>10}/{len(y_true)} | {cnn_raw_metrics['correct_count']:>10}/{len(y_true)} | {cnn_override_metrics['correct_count']:>10}/{len(y_true)}")
    print(f"{'Macro Precision':<25} | {gru_metrics['macro_precision']:>16.4f} | {cnn_raw_metrics['macro_precision']:>16.4f} | {cnn_override_metrics['macro_precision']:>16.4f}")
    print(f"{'Macro Recall':<25} | {gru_metrics['macro_recall']:>16.4f} | {cnn_raw_metrics['macro_recall']:>16.4f} | {cnn_override_metrics['macro_recall']:>16.4f}")
    print(f"{'Macro F1':<25} | {gru_metrics['macro_f1']:>16.4f} | {cnn_raw_metrics['macro_f1']:>16.4f} | {cnn_override_metrics['macro_f1']:>16.4f}")
    print(f"{'Weighted F1':<25} | {gru_metrics['weighted_f1']:>16.4f} | {cnn_raw_metrics['weighted_f1']:>16.4f} | {cnn_override_metrics['weighted_f1']:>16.4f}")

    # 5. Per-class comparison
    print("\n" + "=" * 80)
    print("PER-CLASS F1-SCORE COMPARISON")
    print("=" * 80)
    print(f"{'Class':<16} | {'Support':>7} | {'GRU F1':>9} | {'CNN Raw F1':>11} | {'CNN Prod F1':>11}")
    print("-" * 65)
    for c in CLASS_NAMES:
        g_f1 = gru_metrics["classification_report"][c]["f1-score"]
        c_raw_f1 = cnn_raw_metrics["classification_report"][c]["f1-score"]
        c_prod_f1 = cnn_override_metrics["classification_report"][c]["f1-score"]
        sup = int(gru_metrics["classification_report"][c]["support"])
        print(f"{c:<16} | {sup:>7} | {g_f1:>9.2f} | {c_raw_f1:>11.2f} | {c_prod_f1:>11.2f}")

    # 6. Critical Error Analysis on Fighting, Explosion, and NormalVideos
    print("\n" + "=" * 80)
    print("TARGET CLASS ERROR ANALYSIS (Fighting, Explosion, NormalVideos)")
    print("=" * 80)
    target_classes = ["Fighting", "Explosion", "NormalVideos"]
    for tc in target_classes:
        print(f"\n--- Ground Truth: {tc} ---")
        matches = [rec for rec in per_video_records if rec["ground_truth_class"] == tc]
        for m in matches:
            vname = m["video"]
            gru_p = m["gru"]
            cnn_p = m["cnn_raw"]
            cnn_ov = m["cnn_production_override"]
            print(f"  Video: {vname}")
            print(f"    GRU:      Predicted {gru_p['predicted_class']:<14} (Conf: {gru_p['confidence']:.2f}) | Fighting: {gru_p['fighting_prob']:.2f}, Explosion: {gru_p['explosion_prob']:.2f}, Normal: {gru_p['normal_prob']:.2f} | {'CORRECT' if gru_p['is_correct'] else 'WRONG'}")
            print(f"    CNN Raw:  Predicted {cnn_p['predicted_class']:<14} (Conf: {cnn_p['confidence']:.2f}) | Fighting: {cnn_p['fighting_prob']:.2f}, Explosion: {cnn_p['explosion_prob']:.2f}, Normal: {cnn_p['normal_prob']:.2f} | {'CORRECT' if cnn_p['is_correct'] else 'WRONG'}")
            print(f"    CNN Prod: Predicted {cnn_ov['predicted_class']:<14} (Conf: {cnn_ov['confidence']:.2f}) | {'CORRECT' if cnn_ov['is_correct'] else 'WRONG'}")

    # 7. Prediction Distribution
    print("\n" + "=" * 80)
    print("PREDICTION DISTRIBUTIONS (Counts predicted by each model)")
    print("=" * 80)
    gru_pred_counts = defaultdict(int)
    cnn_raw_counts = defaultdict(int)
    cnn_prod_counts = defaultdict(int)

    for rec in per_video_records:
        gru_pred_counts[rec["gru"]["predicted_class"]] += 1
        cnn_raw_counts[rec["cnn_raw"]["predicted_class"]] += 1
        cnn_prod_counts[rec["cnn_production_override"]["predicted_class"]] += 1

    print(f"{'Class':<16} | {'True Support':>12} | {'GRU Predicted':>14} | {'CNN Raw Pred':>13} | {'CNN Prod Pred':>13}")
    print("-" * 75)
    for c in CLASS_NAMES:
        sup = sum(1 for r in per_video_records if r["ground_truth_class"] == c)
        print(f"{c:<16} | {sup:>12} | {gru_pred_counts[c]:>14} | {cnn_raw_counts[c]:>13} | {cnn_prod_counts[c]:>13}")

    # Save reports
    with open(REPORT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "evaluated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "total_test_videos": len(y_true),
            "temporal_gru_v1": gru_metrics,
            "full14_v1_raw": cnn_raw_metrics,
            "full14_v1_production": cnn_override_metrics
        }, f, indent=2)

    with open(DETAILED_PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        json.dump(per_video_records, f, indent=2)

    print(f"\nSaved Comparative Report:      {REPORT_JSON_PATH}")
    print(f"Saved Per-Video Predictions:   {DETAILED_PREDICTIONS_PATH}")

    verify_safety()
    print("\n" + "=" * 80)
    print("PHASE 4 EVALUATION COMPLETED SUCCESSFULLY")
    print("=" * 80)

if __name__ == "__main__":
    main()
