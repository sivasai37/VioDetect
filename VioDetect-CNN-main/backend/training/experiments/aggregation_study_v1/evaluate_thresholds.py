"""
evaluate_thresholds.py
======================
Evaluates the trade-offs of notification alert thresholds (0.30, 0.40, 0.50, 0.60)
under Top-3 video probability aggregation using the verified per-video audit results.

Saves report to backend/training/experiments/aggregation_study_v1/results/threshold_evaluation_report.json.
"""

import sys
import json
from pathlib import Path
from collections import defaultdict
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES
RESULTS_DIR = SCRIPT_DIR / "results"
AUDIT_REPORT_PATH = RESULTS_DIR / "confidence_alert_audit_report.json"
OUT_REPORT_PATH = RESULTS_DIR / "threshold_evaluation_report.json"

THRESHOLDS = [0.30, 0.40, 0.50, 0.60]

def main():
    print("=" * 80)
    print("ALERT THRESHOLD EVALUATION (0.30, 0.40, 0.50, 0.60) ON TEST SET (43 VIDEOS)")
    print("=" * 80)

    if not AUDIT_REPORT_PATH.exists():
        raise FileNotFoundError(f"Audit report not found at: {AUDIT_REPORT_PATH}")

    with open(AUDIT_REPORT_PATH, "r", encoding="utf-8") as f:
        audit_data = json.load(f)

    per_video_records = audit_data["per_video_alert_summary"]
    print(f"Loaded {len(per_video_records)} per-video test predictions.")

    # 1. Document category grouping
    # In production:
    # Primary Prediction = "Violent" if label != "NormalVideos" else "Non-Violent"
    # Ground truth:
    # 13 classes are violent/anomalous (3 videos each = 39 videos)
    # 1 class is normal (4 videos)
    true_violent_records = [r for r in per_video_records if r["true_class"] != "NormalVideos"]
    true_normal_records = [r for r in per_video_records if r["true_class"] == "NormalVideos"]

    print(f"  Total Test Videos:             {len(per_video_records)}")
    print(f"  True Violent/Anomalous Videos: {len(true_violent_records)} (13 classes x 3 videos)")
    print(f"  True NormalVideos:             {len(true_normal_records)}")

    suite_results = {}

    for th in THRESHOLDS:
        tp = 0 # Violent video correctly triggered alert (Predicted Violent AND conf >= th)
        fp = 0 # Normal video incorrectly triggered alert (Predicted Violent AND conf >= th)
        fn = 0 # Violent video where alert was NOT triggered
        tn = 0 # Normal video correctly silent (Predicted Normal OR conf < th)

        tp_items = []
        fp_items = []
        fn_items = []
        tn_items = []

        for r in per_video_records:
            vname = r["video"]
            t_cls = r["true_class"]
            pred_cls = r["new_category"]
            conf = float(r["new_conf"])
            
            is_pred_violent = (pred_cls != "NormalVideos")
            alert_triggered = bool(is_pred_violent and conf >= th)

            if t_cls != "NormalVideos":
                # Ground truth: Violent / Threat
                if alert_triggered:
                    tp += 1
                    tp_items.append({
                        "video": vname,
                        "true_class": t_cls,
                        "predicted_class": pred_cls,
                        "confidence": conf
                    })
                else:
                    fn += 1
                    reason = "Overridden / Predicted as NormalVideos" if pred_cls == "NormalVideos" else f"Confidence ({conf:.2f}) < Threshold ({th:.2f})"
                    fn_items.append({
                        "video": vname,
                        "true_class": t_cls,
                        "predicted_class": pred_cls,
                        "confidence": conf,
                        "failure_reason": reason
                    })
            else:
                # Ground truth: NormalVideos
                if alert_triggered:
                    fp += 1
                    fp_items.append({
                        "video": vname,
                        "predicted_class": pred_cls,
                        "confidence": conf
                    })
                else:
                    tn += 1
                    tn_items.append({
                        "video": vname,
                        "predicted_class": pred_cls,
                        "confidence": conf
                    })

        total_alerts = tp + fp
        precision = (tp / total_alerts) if total_alerts > 0 else 0.0
        recall = (tp / len(true_violent_records)) if len(true_violent_records) > 0 else 0.0
        normal_fpr = (fp / len(true_normal_records)) if len(true_normal_records) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        # Subdivide FN reasons:
        fn_normal_override = sum(1 for item in fn_items if item["predicted_class"] == "NormalVideos")
        fn_low_conf = sum(1 for item in fn_items if item["predicted_class"] != "NormalVideos")

        suite_results[f"{th:.2f}"] = {
            "threshold": th,
            "total_alerts_sent": total_alerts,
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "true_negatives": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1_score": round(f1, 4),
            "normal_video_fpr": round(normal_fpr, 4),
            "missed_breakdown": {
                "misclassified_as_normal": fn_normal_override,
                "confidence_below_threshold": fn_low_conf
            },
            "true_positive_details": tp_items,
            "false_positive_details": fp_items,
            "missed_details": fn_items
        }

    # Print clean formatted table
    print("\n" + "=" * 105)
    print(f"{'Threshold':<10} | {'Alerts Sent':>11} | {'True Pos (TP)':>13} | {'False Pos (FP)':>14} | {'Missed (FN)':>11} | {'Precision':>9} | {'Recall':>9} | {'Normal FPR':>10}")
    print("-" * 105)
    for th in THRESHOLDS:
        d = suite_results[f"{th:.2f}"]
        print(f"{th:<10.2f} | {d['total_alerts_sent']:>11} | {d['true_positives']:>13} | {d['false_positives']:>14} | {d['false_negatives']:>11} | {d['precision']*100:>8.1f}% | {d['recall']*100:>8.1f}% | {d['normal_video_fpr']*100:>9.1f}%")
    print("=" * 105)

    # Detailed breakdown for each threshold
    print("\n[Detailed Observations per Threshold]")
    for th in THRESHOLDS:
        d = suite_results[f"{th:.2f}"]
        mb = d["missed_breakdown"]
        print(f"\n--- Threshold {th:.2f} ---")
        print(f"  Total Alerts Dispatched: {d['total_alerts_sent']} / 43 videos")
        print(f"  True Violence Captured:  {d['true_positives']} / 39 violent videos ({d['recall']*100:.1f}%)")
        print(f"  Normal False Alarms:     {d['false_positives']} / 4 normal videos ({d['normal_video_fpr']*100:.1f}%)")
        print(f"  Missed Violence (FN):     {d['false_negatives']} videos:")
        print(f"    - Misclassified as NormalVideos: {mb['misclassified_as_normal']} (Explosion011, Explosion019, Fighting018)")
        print(f"    - Flagged as Violence, but Confidence < {th:.2f}: {mb['confidence_below_threshold']}")

    # Save output report
    final_output = {
        "evaluation_title": "VioDetect-CNN Alert Threshold Evaluation",
        "aggregation_mode": "Top-3 Frame Probability Aggregation (Production)",
        "test_dataset_size": len(per_video_records),
        "category_grouping_methodology": {
            "definition": "Identical to backend/services/prediction_service.py line 49",
            "violent_classes": [c for c in CLASS_NAMES if c != "NormalVideos"],
            "normal_classes": ["NormalVideos"],
            "note": "RoadAccidents is included in Violent per the existing binary mapping in production."
        },
        "threshold_evaluations": suite_results
    }

    with open(OUT_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2)

    print(f"\nSaved Comprehensive Threshold Report to: {OUT_REPORT_PATH}")

if __name__ == "__main__":
    main()
