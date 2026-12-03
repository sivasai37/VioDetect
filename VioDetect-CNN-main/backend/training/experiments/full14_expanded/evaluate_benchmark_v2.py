"""
evaluate_benchmark_v2.py
========================
Controlled benchmark evaluation comparing:
1. Production Model: backend/model/best_cnn_model.h5
2. V2 Candidate Model: backend/training/experiments/full14_expanded/models/best_cnn_model_v2.h5

Strict Safeguards:
- Read-only evaluation on backend/training/experiments/full14_expanded/dataset_v2/test/
- 43 held-out test videos (430 frames total, 10 frames/video)
- Identical preprocessing: ResNet50 preprocess_input (ImageNet mean subtraction)
- Identical Top-3 video-level aggregation with NormalVideos override threshold (0.35)
- Preserves 14-class alphabetical order (CLASS_NAMES)
- Outputs saved strictly to: backend/training/experiments/full14_expanded/benchmark_v2/
"""

import os
import sys
import re
import time
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

# Add backend directory to sys.path
EXP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EXP_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService
from config import Config

# File Paths
TEST_DIR = EXP_DIR / "dataset_v2" / "test"
OUT_DIR = EXP_DIR / "benchmark_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PROD_MODEL_PATH = BACKEND_DIR / "model" / "best_cnn_model.h5"
V2_MODEL_PATH = EXP_DIR / "models" / "best_cnn_model_v2.h5"

OVERRIDE_THRESHOLD = Config.NORMAL_VIDEO_THRESHOLD_VIDEO  # 0.35
TOP_K = 3


def load_model_from_weights(weights_path: Path):
    """Builds ResNet50 architecture and loads weights in read-only mode."""
    print(f"Loading weights from: {weights_path}")
    service = ModelService()
    model = service._build_model(num_classes=len(CLASS_NAMES))
    model.load_weights(str(weights_path))
    return model


def preprocess_frame_file(frame_path: Path) -> np.ndarray:
    """Preprocesses a frame image identically to production video_service/image_utils."""
    img = cv2.imread(str(frame_path))
    if img is None:
        raise ValueError(f"Could not read image: {frame_path}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
    from tensorflow.keras.applications.resnet50 import preprocess_input
    return preprocess_input(img_resized.astype(np.float32))


def aggregate_video_predictions(frame_predictions: np.ndarray, k: int = TOP_K, override_threshold: float = OVERRIDE_THRESHOLD):
    """
    Applies Top-K frame probability aggregation with NormalVideos override.
    Matches backend/services/prediction_service.py lines 34-55 exactly.
    """
    eff_k = min(k, frame_predictions.shape[0])
    sorted_probs = np.sort(frame_predictions, axis=0)[::-1]
    top_k_means = np.mean(sorted_probs[:eff_k, :], axis=0)
    total_sum = np.sum(top_k_means)
    norm_probs = top_k_means / total_sum if total_sum > 0 else np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))

    predicted_class_idx = int(np.argmax(norm_probs))
    confidence = float(norm_probs[predicted_class_idx])
    label = CLASS_NAMES[predicted_class_idx]

    # NormalVideos threshold override
    normal_idx = CLASS_NAMES.index("NormalVideos")
    normal_score = float(norm_probs[normal_idx])
    override_applied = False

    if label != "NormalVideos" and normal_score > override_threshold:
        override_applied = True
        label = "NormalVideos"
        confidence = normal_score
        predicted_class_idx = normal_idx

    return {
        "pred_class": label,
        "pred_idx": predicted_class_idx,
        "confidence": confidence,
        "normal_score": normal_score,
        "override_applied": override_applied,
        "norm_probs": norm_probs
    }


def evaluate_model_on_test_set(model, video_dict):
    """Runs video-level evaluation on all 43 test videos."""
    results = []
    latencies = []

    for (true_class, video_stem), frame_paths in sorted(video_dict.items()):
        # Load and preprocess all frames
        t0 = time.time()
        frames_array = np.array([preprocess_frame_file(fp) for fp in frame_paths])
        
        # Inference
        preds = model.predict(frames_array, verbose=0)
        
        # Aggregation
        agg = aggregate_video_predictions(preds)
        elapsed = time.time() - t0
        latencies.append(elapsed)

        is_correct = (agg["pred_class"] == true_class)
        results.append({
            "video_stem": video_stem,
            "true_class": true_class,
            "pred_class": agg["pred_class"],
            "confidence": round(agg["confidence"], 4),
            "normal_score": round(agg["normal_score"], 4),
            "override_applied": agg["override_applied"],
            "is_correct": is_correct,
            "latency_ms": round(elapsed * 1000, 2),
            "frame_count": len(frame_paths)
        })

    return results, latencies


def plot_and_save_confusion_matrix(y_true, y_pred, title, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        cbar=True
    )
    plt.title(title, fontsize=14, pad=15)
    plt.ylabel("True Class", fontsize=12)
    plt.xlabel("Predicted Class", fontsize=12)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    return cm


def compute_metrics_table(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_NAMES, average="macro", zero_division=0)
    p_wt, r_wt, f1_wt, _ = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_NAMES, average="weighted", zero_division=0)

    p_per, r_per, f1_per, supp_per = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_NAMES, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)

    per_class_rows = []
    for i, c in enumerate(CLASS_NAMES):
        tp = int(cm[i, i])
        fp = int(np.sum(cm[:, i]) - tp)
        fn = int(np.sum(cm[i, :]) - tp)
        support = int(supp_per[i])

        per_class_rows.append({
            "class": c,
            "support": support,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": round(float(p_per[i]), 4),
            "recall": round(float(r_per[i]), 4),
            "f1_score": round(float(f1_per[i]), 4)
        })

    summary = {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(p_macro), 4),
        "macro_recall": round(float(r_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_f1": round(float(f1_wt), 4),
        "total_videos": len(y_true),
        "correct_videos": int(sum(1 for t, p in zip(y_true, y_pred) if t == p))
    }

    return summary, pd.DataFrame(per_class_rows)


def run_benchmark():
    print("=" * 80)
    print(" VioDetect-CNN CONTROLLED MODEL BENCHMARK EVALUATION ")
    print("=" * 80)
    print(f"Test Partition Root: {TEST_DIR}")
    print(f"Production Model:    {PROD_MODEL_PATH}")
    print(f"V2 Candidate Model:  {V2_MODEL_PATH}")
    print(f"Output Directory:    {OUT_DIR}")
    print("=" * 80)

    # 1. Discover all test videos and frames
    video_frames = defaultdict(list)
    for f in sorted(TEST_DIR.glob("*/*.jpg")):
        cls = f.parent.name
        m = re.match(r"^(.*)_f\d+\.jpg$", f.name)
        vstem = m.group(1) if m else f.stem
        video_frames[(cls, vstem)].append(f)

    print(f"\nDiscovered {len(video_frames)} test videos ({sum(len(v) for v in video_frames.values())} frames total).")
    assert len(video_frames) == 43, f"Expected 43 test videos, found {len(video_frames)}"

    # 2. Evaluate Production Model
    print("\n--- [1/2] Evaluating Production Baseline Model ---")
    prod_model = load_model_from_weights(PROD_MODEL_PATH)
    prod_results, prod_latencies = evaluate_model_on_test_set(prod_model, video_frames)
    prod_avg_latency = float(np.mean(prod_latencies))

    # 3. Evaluate V2 Candidate Model
    print("\n--- [2/2] Evaluating V2 Candidate Model ---")
    v2_model = load_model_from_weights(V2_MODEL_PATH)
    v2_results, v2_latencies = evaluate_model_on_test_set(v2_model, video_frames)
    v2_avg_latency = float(np.mean(v2_latencies))

    # 4. Compute Metrics
    y_true = [r["true_class"] for r in prod_results]
    y_pred_prod = [r["pred_class"] for r in prod_results]
    y_pred_v2 = [r["pred_class"] for r in v2_results]

    prod_summary, prod_df = compute_metrics_table(y_true, y_pred_prod)
    v2_summary, v2_df = compute_metrics_table(y_true, y_pred_v2)

    # 5. Save Classification Reports CSV
    prod_csv_path = OUT_DIR / "production_classification_report.csv"
    v2_csv_path = OUT_DIR / "v2_classification_report.csv"
    prod_df.to_csv(prod_csv_path, index=False)
    v2_df.to_csv(v2_csv_path, index=False)
    print(f"\nSaved production report to: {prod_csv_path}")
    print(f"Saved V2 report to:         {v2_csv_path}")

    # 6. Save Confusion Matrices PNG
    prod_cm_path = OUT_DIR / "production_confusion_matrix.png"
    v2_cm_path = OUT_DIR / "v2_confusion_matrix.png"
    prod_cm = plot_and_save_confusion_matrix(y_true, y_pred_prod, "Production Model - Video Confusion Matrix", prod_cm_path)
    v2_cm = plot_and_save_confusion_matrix(y_true, y_pred_v2, "V2 Candidate Model - Video Confusion Matrix", v2_cm_path)
    print(f"Saved production confusion matrix to: {prod_cm_path}")
    print(f"Saved V2 confusion matrix to:         {v2_cm_path}")

    # 7. Build and Save Predictions CSV
    pred_rows = []
    for pr, vr in zip(prod_results, v2_results):
        assert pr["video_stem"] == vr["video_stem"]
        
        # Outcome categorization
        if pr["is_correct"] and vr["is_correct"]:
            outcome = "Both Correct"
        elif not pr["is_correct"] and vr["is_correct"]:
            outcome = "V2 Fixed (Improvement)"
        elif pr["is_correct"] and not vr["is_correct"]:
            outcome = "V2 Degraded (Regression)"
        else:
            outcome = "Both Incorrect"

        pred_rows.append({
            "video_stem": pr["video_stem"],
            "true_class": pr["true_class"],
            "prod_pred": pr["pred_class"],
            "prod_confidence": pr["confidence"],
            "prod_normal_score": pr["normal_score"],
            "prod_correct": pr["is_correct"],
            "v2_pred": vr["pred_class"],
            "v2_confidence": vr["confidence"],
            "v2_normal_score": vr["normal_score"],
            "v2_correct": vr["is_correct"],
            "outcome_comparison": outcome
        })

    preds_df = pd.DataFrame(pred_rows)
    preds_csv_path = OUT_DIR / "benchmark_predictions.csv"
    preds_df.to_csv(preds_csv_path, index=False)
    print(f"Saved benchmark predictions to: {preds_csv_path}")

    # 8. Generate Side-by-Side Comparison Markdown Report
    report_md_path = OUT_DIR / "benchmark_comparison.md"
    write_comparison_markdown(report_md_path, prod_summary, v2_summary, prod_df, v2_df, preds_df, prod_avg_latency, v2_avg_latency)
    print(f"Saved benchmark comparison report to: {report_md_path}")

    # Print summary to console
    print("\n" + "=" * 80)
    print(" CONTROLLED BENCHMARK COMPARISON SUMMARY ")
    print("=" * 80)
    print(f"Metric                 Production       V2 Candidate       Delta (V2 - Prod)")
    print(f"--------------------------------------------------------------------------------")
    print(f"Video Accuracy:        {prod_summary['accuracy']*100:>6.2f}% ({prod_summary['correct_videos']}/43)    {v2_summary['accuracy']*100:>6.2f}% ({v2_summary['correct_videos']}/43)      {(v2_summary['accuracy'] - prod_summary['accuracy'])*100:>+6.2f}%")
    print(f"Macro Precision:       {prod_summary['macro_precision']*100:>6.2f}%           {v2_summary['macro_precision']*100:>6.2f}%             {(v2_summary['macro_precision'] - prod_summary['macro_precision'])*100:>+6.2f}%")
    print(f"Macro Recall:          {prod_summary['macro_recall']*100:>6.2f}%           {v2_summary['macro_recall']*100:>6.2f}%             {(v2_summary['macro_recall'] - prod_summary['macro_recall'])*100:>+6.2f}%")
    print(f"Macro F1-Score:        {prod_summary['macro_f1']*100:>6.2f}%           {v2_summary['macro_f1']*100:>6.2f}%             {(v2_summary['macro_f1'] - prod_summary['macro_f1'])*100:>+6.2f}%")
    print(f"Weighted F1-Score:     {prod_summary['weighted_f1']*100:>6.2f}%           {v2_summary['weighted_f1']*100:>6.2f}%             {(v2_summary['weighted_f1'] - prod_summary['weighted_f1'])*100:>+6.2f}%")
    print(f"Avg Latency / Video:   {prod_avg_latency*1000:>6.1f} ms          {v2_avg_latency*1000:>6.1f} ms            {(v2_avg_latency - prod_avg_latency)*1000:>+6.1f} ms")
    print("=" * 80)


def write_comparison_markdown(report_path: Path, prod_sum, v2_sum, prod_df, v2_df, preds_df, prod_lat, v2_lat):
    lines = []
    lines.append("# VioDetect-CNN: Controlled Model Benchmark Evaluation Report")
    lines.append("")
    lines.append("> **Evaluation Date**: 2026-11-02  ")
    lines.append(f"> **Evaluated Models**: Production Baseline (`best_cnn_model.h5`) vs. V2 Candidate (`best_cnn_model_v2.h5`)  ")
    lines.append(f"> **Held-Out Test Partition**: `backend/training/experiments/full14_expanded/dataset_v2/test/` (43 Videos / 430 Frames)  ")
    lines.append(f"> **Inference Protocol**: ResNet50 Preprocessing + Top-3 Frame Probability Aggregation + NormalVideos Override (0.35)  ")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Important Benchmark Limitation & Disclosure")
    lines.append("")
    lines.append("> [!IMPORTANT]")
    lines.append("> **Test Partition Context & Limitation Disclosure**:")
    lines.append("> The 43-video test set evaluated in this benchmark represents the pre-established baseline held-out split (3 videos for each of the 13 violence classes, and 4 videos for NormalVideos).")
    lines.append("> Because this exact 43-video subset was partitioned as the held-out set during earlier project development, **these benchmark numbers must NOT be interpreted as an independent final generalization estimate across unseen external domains**.")
    lines.append("> Rather, this is a **rigorously controlled internal head-to-head comparison** that isolates the precise empirical effect of augmenting the training library with 374 official `Anomaly_Train` videos.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Side-by-Side Summary")
    lines.append("")
    lines.append("| Metric | Production Model | V2 Candidate Model | Absolute Delta (V2 - Prod) | Relative Change |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    acc_diff = (v2_sum["accuracy"] - prod_sum["accuracy"]) * 100
    p_diff = (v2_sum["macro_precision"] - prod_sum["macro_precision"]) * 100
    r_diff = (v2_sum["macro_recall"] - prod_sum["macro_recall"]) * 100
    f1_diff = (v2_sum["macro_f1"] - prod_sum["macro_f1"]) * 100
    wf1_diff = (v2_sum["weighted_f1"] - prod_sum["weighted_f1"]) * 100
    lat_diff = (v2_lat - prod_lat) * 1000

    lines.append(f"| **Video Accuracy** | **{prod_sum['accuracy']*100:.2f}%** ({prod_sum['correct_videos']}/43) | **{v2_sum['accuracy']*100:.2f}%** ({v2_sum['correct_videos']}/43) | **{acc_diff:+.2f}%** | {acc_diff/max(prod_sum['accuracy']*100, 1e-5)*100:+.2f}% |")
    lines.append(f"| **Macro Precision** | **{prod_sum['macro_precision']*100:.2f}%** | **{v2_sum['macro_precision']*100:.2f}%** | **{p_diff:+.2f}%** | {p_diff/max(prod_sum['macro_precision']*100, 1e-5)*100:+.2f}% |")
    lines.append(f"| **Macro Recall** | **{prod_sum['macro_recall']*100:.2f}%** | **{v2_sum['macro_recall']*100:.2f}%** | **{r_diff:+.2f}%** | {r_diff/max(prod_sum['macro_recall']*100, 1e-5)*100:+.2f}% |")
    lines.append(f"| **Macro F1-Score** | **{prod_sum['macro_f1']*100:.2f}%** | **{v2_sum['macro_f1']*100:.2f}%** | **{f1_diff:+.2f}%** | {f1_diff/max(prod_sum['macro_f1']*100, 1e-5)*100:+.2f}% |")
    lines.append(f"| **Weighted F1-Score** | **{prod_sum['weighted_f1']*100:.2f}%** | **{v2_sum['weighted_f1']*100:.2f}%** | **{wf1_diff:+.2f}%** | {wf1_diff/max(prod_sum['weighted_f1']*100, 1e-5)*100:+.2f}% |")
    lines.append(f"| **Avg Latency / Video** | **{prod_lat*1000:.1f} ms** | **{v2_lat*1000:.1f} ms** | **{lat_diff:+.1f} ms** | - |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Per-Class Performance Comparison")
    lines.append("")
    lines.append("| Class Name | Support | Prod Prec | Prod Rec | Prod F1 | V2 Prec | V2 Rec | V2 F1 | Delta F1 (V2 - Prod) | Status |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    improved_classes = []
    worsened_classes = []
    neutral_classes = []

    for i, c in enumerate(CLASS_NAMES):
        p_row = prod_df[prod_df["class"] == c].iloc[0]
        v_row = v2_df[v2_df["class"] == c].iloc[0]
        f1_d = v_row["f1_score"] - p_row["f1_score"]

        if f1_d > 0.001:
            status = "🟢 Improved"
            improved_classes.append((c, f1_d))
        elif f1_d < -0.001:
            status = "🔴 Worsened"
            worsened_classes.append((c, f1_d))
        else:
            status = "⚪ Unchanged"
            neutral_classes.append(c)

        lines.append(
            f"| **{c}** | {p_row['support']} | {p_row['precision']*100:.1f}% | {p_row['recall']*100:.1f}% | {p_row['f1_score']*100:.1f}% | "
            f"{v_row['precision']*100:.1f}% | {v_row['recall']*100:.1f}% | {v_row['f1_score']*100:.1f}% | "
            f"**{f1_d*100:+.1f}%** | {status} |"
        )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Class-Level Diagnostic Analysis")
    lines.append("")
    lines.append("### Improved Classes:")
    if improved_classes:
        for c, d in sorted(improved_classes, key=lambda x: x[1], reverse=True):
            lines.append(f"- **{c}**: F1 improved by **{d*100:+.2f}%**")
    else:
        lines.append("- *None*")
    lines.append("")

    lines.append("### Worsened Classes:")
    if worsened_classes:
        for c, d in sorted(worsened_classes, key=lambda x: x[1]):
            lines.append(f"- **{c}**: F1 decreased by **{d*100:+.2f}%**")
    else:
        lines.append("- *None*")
    lines.append("")

    lines.append("### Frequently Confused Pairs:")
    # Analyze confusion pairs in V2 vs Production
    confused_prod = []
    confused_v2 = []
    for r in preds_df.itertuples():
        if not r.prod_correct:
            confused_prod.append((r.true_class, r.prod_pred))
        if not r.v2_correct:
            confused_v2.append((r.true_class, r.v2_pred))

    lines.append("**Production Confusions:**")
    for t, p in sorted(confused_prod):
        lines.append(f"- `{t}` mistakenly classified as `{p}`")
    lines.append("")
    lines.append("**V2 Candidate Confusions:**")
    for t, p in sorted(confused_v2):
        lines.append(f"- `{t}` mistakenly classified as `{p}`")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Head-to-Head Video Predictions")
    lines.append("")
    lines.append("| Video Name | True Class | Production Prediction (Conf) | V2 Prediction (Conf) | Outcome |")
    lines.append("| :--- | :--- | :--- | :--- | :--- |")
    for r in preds_df.itertuples():
        p_str = f"{r.prod_pred} ({r.prod_confidence*100:.1f}%)"
        v_str = f"{r.v2_pred} ({r.v2_confidence*100:.1f}%)"
        outcome_badge = (
            "✅ Both Correct" if r.outcome_comparison == "Both Correct"
            else "🟢 **V2 Fixed**" if r.outcome_comparison == "V2 Fixed (Improvement)"
            else "🔴 **V2 Degraded**" if r.outcome_comparison == "V2 Degraded (Regression)"
            else "❌ Both Incorrect"
        )
        lines.append(f"| `{r.video_stem}` | **{r.true_class}** | {p_str} | {v_str} | {outcome_badge} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. Summary Verdict: Does V2 Genuinely Outperform Production?")
    lines.append("")
    if v2_sum["accuracy"] > prod_sum["accuracy"] and v2_sum["macro_f1"] >= prod_sum["macro_f1"]:
        lines.append(f"**Verdict: YES, V2 OUTPERFORMS PRODUCTION.**  ")
        lines.append(f"The V2 candidate model demonstrates higher video-level accuracy ({v2_sum['accuracy']*100:.2f}% vs. {prod_sum['accuracy']*100:.2f}%) and improved F1-score across the held-out test corpus.")
    elif v2_sum["accuracy"] == prod_sum["accuracy"]:
        lines.append(f"**Verdict: COMPARABLE / TIE.**  ")
        lines.append(f"The V2 candidate achieves identical video-level accuracy ({v2_sum['accuracy']*100:.2f}%). Differences lie in per-class trade-offs.")
    else:
        lines.append(f"**Verdict: NO, V2 DOES NOT OUTPERFORM PRODUCTION ON THIS SPLIT.**  ")
        lines.append(f"The baseline model achieves higher overall accuracy ({prod_sum['accuracy']*100:.2f}% vs. {v2_sum['accuracy']*100:.2f}%).")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_benchmark()

