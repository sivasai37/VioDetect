import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np

# Add backend directory to sys.path
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

def analyze_confusion(eval_json_path: Path):
    if not eval_json_path.exists():
        print(f"Error: Evaluation file not found: {eval_json_path}")
        return

    with open(eval_json_path, "r") as fp:
        data = json.load(fp)

    cm = np.array(data["confusion_matrix"])
    model_name = data.get("model_name", "model")
    n_classes = len(CLASS_NAMES)

    print("=" * 80)
    print(f"AUTOMATED 14-CLASS ERROR ANALYSIS & CONFUSION PAIR RANKING: {model_name}")
    print("=" * 80)

    # Collect all off-diagonal confusion pairs
    confusions = []
    for actual_idx in range(n_classes):
        actual_name = CLASS_NAMES[actual_idx]
        total_actual = np.sum(cm[actual_idx, :])
        for pred_idx in range(n_classes):
            if actual_idx != pred_idx:
                count = cm[actual_idx, pred_idx]
                if count > 0:
                    pct = (count / total_actual * 100) if total_actual > 0 else 0.0
                    confusions.append({
                        "actual": actual_name,
                        "predicted": CLASS_NAMES[pred_idx],
                        "count": int(count),
                        "actual_total": int(total_actual),
                        "confusion_rate": round(pct, 2)
                    })

    # Sort by count descending
    confusions.sort(key=lambda x: x["count"], reverse=True)

    print("\nTop Misclassified Class Pairs (Ranked by Frequency):")
    print("-" * 75)
    print("{:<18} -> {:<18} | {:<8} | {:<16}".format(
        "Actual Class", "Predicted Class", "Count", "Confusion Rate"
    ))
    print("-" * 75)
    for c in confusions[:15]:
        print("{:<18} -> {:<18} | {:<8d} | {:<5.2f}%".format(
            c["actual"], c["predicted"], c["count"], c["confusion_rate"]
        ))
    print("-" * 75)

    # Specific focus: NormalVideos <-> RoadAccidents
    normal_idx = CLASS_NAMES.index("NormalVideos")
    road_idx = CLASS_NAMES.index("RoadAccidents")
    
    norm_to_road = cm[normal_idx, road_idx]
    norm_total = np.sum(cm[normal_idx, :])
    norm_to_road_pct = (norm_to_road / norm_total * 100) if norm_total > 0 else 0.0

    road_to_norm = cm[road_idx, normal_idx]
    road_total = np.sum(cm[road_idx, :])
    road_to_norm_pct = (road_to_norm / road_total * 100) if road_total > 0 else 0.0

    print("\nTarget Problem Check (NormalVideos vs RoadAccidents):")
    print(f"  Actual NormalVideos  -> Predicted RoadAccidents: {norm_to_road} / {norm_total} ({norm_to_road_pct:.2f}%)")
    print(f"  Actual RoadAccidents -> Predicted NormalVideos:  {road_to_norm} / {road_total} ({road_to_norm_pct:.2f}%)")
    print("=" * 80)

    # Write report
    report_file = RESULTS_DIR / f"error_analysis_{model_name}.json"
    with open(report_file, "w") as fp:
        json.dump({
            "model_name": model_name,
            "top_confusions": confusions,
            "target_pairs": {
                "NormalVideos_to_RoadAccidents": {"count": int(norm_to_road), "total": int(norm_total), "rate_pct": norm_to_road_pct},
                "RoadAccidents_to_NormalVideos": {"count": int(road_to_norm), "total": int(road_total), "rate_pct": road_to_norm_pct}
            }
        }, fp, indent=2)
    print(f"Saved error analysis to: {report_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze 14-class confusion matrices")
    parser.add_argument("--eval-file", type=str, required=True, help="Path to evaluation JSON output")
    args = parser.parse_args()
    analyze_confusion(Path(args.eval_file))
