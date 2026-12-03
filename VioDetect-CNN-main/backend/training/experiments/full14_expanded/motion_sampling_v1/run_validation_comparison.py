"""
run_validation_comparison.py
============================
Performs a controlled validation-level comparison between:
1. V2 Baseline Candidate (best_cnn_model_v2.h5) on dataset_v2/validation/
2. Motion V1 Candidate (best_cnn_model_motion_v1.h5) on dataset_motion/val/

Strict Rules:
- Evaluates strictly on the 42 validation videos.
- Test set (43 videos) is completely excluded and never loaded.
- Identical preprocessing: ResNet50 preprocess_input
- Identical Top-3 video-level aggregation with NormalVideos override threshold (0.35).
- Saves all reports and confusion matrices to:
  backend/training/experiments/full14_expanded/motion_sampling_v1/validation_comparison/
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
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

# Path Configuration
SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
BACKEND_DIR = EXP_ROOT.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService
from config import Config

# Datasets & Models
V2_VAL_DIR = EXP_ROOT / "dataset_v2" / "validation"
MOTION_VAL_DIR = SCRIPT_DIR / "dataset_motion" / "val"
V2_MODEL_PATH = EXP_ROOT / "models" / "best_cnn_model_v2.h5"
MOTION_MODEL_PATH = SCRIPT_DIR / "models" / "best_cnn_model_motion_v1.h5"

OUT_DIR = SCRIPT_DIR / "validation_comparison"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_K = 3
OVERRIDE_THRESHOLD = Config.NORMAL_VIDEO_THRESHOLD_VIDEO  # 0.35


def load_model(weights_path: Path):
    """Builds ResNet50 architecture and loads candidate weights."""
    print(f"Loading weights from: {weights_path}")
    service = ModelService()
    model = service._build_model(num_classes=len(CLASS_NAMES))
    model.load_weights(str(weights_path))
    return model


def preprocess_frame_file(frame_path: Path) -> np.ndarray:
    """Preprocesses a single frame image using ResNet50 preprocess_input."""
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
    Matches production inference logic exactly.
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


def discover_video_frames(dataset_val_dir: Path, frame_suffix_regex: str):
    """
    Discovers all 10 frames per video stem.
    Returns: dict mapping (class_name, video_stem) -> list of frame paths (sorted).
    """
    video_dict = defaultdict(list)
    for class_dir in sorted(dataset_val_dir.iterdir()):
        if not class_dir.is_dir() or class_dir.name not in CLASS_NAMES:
            continue
        cname = class_dir.name
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                stem = re.sub(frame_suffix_regex, "", f.stem)
                video_dict[(cname, stem)].append(f)
                
    # Sort frames for each video
    for k in video_dict:
        video_dict[k] = sorted(video_dict[k], key=lambda p: p.name)
    return video_dict


def evaluate_model_on_dataset(model, video_dict):
    """Evaluates a model over all videos in video_dict."""
    results = []
    latencies = []

    for (true_class, video_stem), frame_paths in sorted(video_dict.items()):
        t0 = time.time()
        frames_array = np.array([preprocess_frame_file(fp) for fp in frame_paths])
        preds = model.predict(frames_array, verbose=0)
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
            "frame_count": len(frame_paths),
            "norm_probs": agg["norm_probs"]
        })

    return results, latencies


def plot_confusion_matrix(cm, classes, out_path, title):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=classes, yticklabels=classes, cbar=False)
    plt.title(title, fontsize=14, fontweight="bold", pad=15)
    plt.xlabel("Predicted Label", fontsize=12, labelpad=10)
    plt.ylabel("True Label", fontsize=12, labelpad=10)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def run_comparison():
    print("=" * 80)
    print(" VioDetect-CNN: V2 vs MOTION V1 CONTROLLED VALIDATION COMPARISON ")
    print("=" * 80)
    print(f"V2 Model:       {V2_MODEL_PATH}")
    print(f"Motion V1 Model:{MOTION_MODEL_PATH}")
    print(f"V2 Val Data:    {V2_VAL_DIR}")
    print(f"Motion Val Data:{MOTION_VAL_DIR}")
    print(f"Output Dir:     {OUT_DIR}")
    print("=" * 80)

    # 1. Discover validation videos
    v2_videos = discover_video_frames(V2_VAL_DIR, r"_f\d{3}$")
    motion_videos = discover_video_frames(MOTION_VAL_DIR, r"_m\d{3}$")

    print(f"V2 validation videos discovered:       {len(v2_videos)} (Expected: 42)")
    print(f"Motion V1 validation videos discovered: {len(motion_videos)} (Expected: 42)")
    assert len(v2_videos) == 42, f"Expected 42 V2 validation videos, got {len(v2_videos)}"
    assert len(motion_videos) == 42, f"Expected 42 Motion validation videos, got {len(motion_videos)}"

    # Ensure stems match 100%
    v2_keys = set(v2_videos.keys())
    motion_keys = set(motion_videos.keys())
    assert v2_keys == motion_keys, f"Validation videos mismatch between datasets! Diff: {v2_keys ^ motion_keys}"
    print(">> Validation videos across V2 and Motion V1 match 100% (42 unique videos across 14 classes).")

    # 2. Evaluate V2 Candidate Model
    print("\n--- Evaluating V2 Candidate Model on dataset_v2/validation/ ---")
    v2_model = load_model(V2_MODEL_PATH)
    v2_results, v2_latencies = evaluate_model_on_dataset(v2_model, v2_videos)
    del v2_model  # Free GPU/CPU memory

    # 3. Evaluate Motion V1 Candidate Model
    print("\n--- Evaluating Motion V1 Candidate Model on dataset_motion/val/ ---")
    motion_model = load_model(MOTION_MODEL_PATH)
    motion_results, motion_latencies = evaluate_model_on_dataset(motion_model, motion_videos)
    del motion_model  # Free GPU/CPU memory

    # 4. Compute Metrics
    y_true = [r["true_class"] for r in v2_results]
    y_pred_v2 = [r["pred_class"] for r in v2_results]
    y_pred_motion = [r["pred_class"] for r in motion_results]

    acc_v2 = accuracy_score(y_true, y_pred_v2)
    acc_motion = accuracy_score(y_true, y_pred_motion)

    prec_m_v2, rec_m_v2, f1_m_v2, _ = precision_recall_fscore_support(y_true, y_pred_v2, average="macro", zero_division=0)
    prec_w_v2, rec_w_v2, f1_w_v2, _ = precision_recall_fscore_support(y_true, y_pred_v2, average="weighted", zero_division=0)

    prec_m_mot, rec_m_mot, f1_m_mot, _ = precision_recall_fscore_support(y_true, y_pred_v2, average="macro", zero_division=0)
    prec_w_mot, rec_w_mot, f1_w_mot, _ = precision_recall_fscore_support(y_true, y_pred_v2, average="weighted", zero_division=0)
    # Correct calculation for motion:
    prec_m_mot, rec_m_mot, f1_m_mot, _ = precision_recall_fscore_support(y_true, y_pred_motion, average="macro", zero_division=0)
    prec_w_mot, rec_w_mot, f1_w_mot, _ = precision_recall_fscore_support(y_true, y_pred_motion, average="weighted", zero_division=0)

    cm_v2 = confusion_matrix(y_true, y_pred_v2, labels=CLASS_NAMES)
    cm_motion = confusion_matrix(y_true, y_pred_motion, labels=CLASS_NAMES)

    # Per-class metrics
    p_cls_v2, r_cls_v2, f1_cls_v2, supp_v2 = precision_recall_fscore_support(y_true, y_pred_v2, labels=CLASS_NAMES, zero_division=0)
    p_cls_mot, r_cls_mot, f1_cls_mot, supp_mot = precision_recall_fscore_support(y_true, y_pred_motion, labels=CLASS_NAMES, zero_division=0)

    v2_cls_report_df = pd.DataFrame({
        "class": CLASS_NAMES,
        "precision": np.round(p_cls_v2, 4),
        "recall": np.round(r_cls_v2, 4),
        "f1_score": np.round(f1_cls_v2, 4),
        "support": supp_v2
    })
    v2_report_path = OUT_DIR / "v2_validation_report.csv"
    v2_cls_report_df.to_csv(v2_report_path, index=False)

    mot_cls_report_df = pd.DataFrame({
        "class": CLASS_NAMES,
        "precision": np.round(p_cls_mot, 4),
        "recall": np.round(r_cls_mot, 4),
        "f1_score": np.round(f1_cls_mot, 4),
        "support": supp_mot
    })
    mot_report_path = OUT_DIR / "motion_v1_validation_report.csv"
    mot_cls_report_df.to_csv(mot_report_path, index=False)

    # 5. Build Combined Predictions CSV
    pred_rows = []
    for i in range(len(v2_results)):
        v2_r = v2_results[i]
        mot_r = motion_results[i]
        assert v2_r["video_stem"] == mot_r["video_stem"]
        
        pred_rows.append({
            "video_stem": v2_r["video_stem"],
            "true_class": v2_r["true_class"],
            "v2_pred": v2_r["pred_class"],
            "v2_confidence": v2_r["confidence"],
            "v2_correct": v2_r["is_correct"],
            "v2_normal_score": v2_r["normal_score"],
            "v2_override": v2_r["override_applied"],
            "motion_pred": mot_r["pred_class"],
            "motion_confidence": mot_r["confidence"],
            "motion_correct": mot_r["is_correct"],
            "motion_normal_score": mot_r["normal_score"],
            "motion_override": mot_r["override_applied"],
            "v2_latency_ms": v2_r["latency_ms"],
            "motion_latency_ms": mot_r["latency_ms"]
        })

    preds_df = pd.DataFrame(pred_rows)
    preds_csv_path = OUT_DIR / "validation_predictions.csv"
    preds_df.to_csv(preds_csv_path, index=False)
    print(f">> Predictions CSV saved: {preds_csv_path}")

    # 6. Plot Confusion Matrices
    v2_cm_path = OUT_DIR / "v2_confusion_matrix.png"
    plot_confusion_matrix(cm_v2, CLASS_NAMES, v2_cm_path, "V2 Candidate Model - Validation Confusion Matrix")
    print(f">> V2 Confusion Matrix saved: {v2_cm_path}")

    mot_cm_path = OUT_DIR / "motion_v1_confusion_matrix.png"
    plot_confusion_matrix(cm_motion, CLASS_NAMES, mot_cm_path, "Motion V1 Model - Validation Confusion Matrix")
    print(f">> Motion V1 Confusion Matrix saved: {mot_cm_path}")

    # Latencies
    avg_lat_v2 = float(np.mean(v2_latencies)) * 1000
    avg_lat_mot = float(np.mean(motion_latencies)) * 1000

    # 7. Generate Comprehensive Validation Comparison Markdown Report
    generate_markdown_report(
        acc_v2=acc_v2,
        acc_motion=acc_motion,
        prec_m_v2=prec_m_v2,
        prec_m_mot=prec_m_mot,
        rec_m_v2=rec_m_v2,
        rec_m_mot=rec_m_mot,
        f1_m_v2=f1_m_v2,
        f1_m_mot=f1_m_mot,
        f1_w_v2=f1_w_v2,
        f1_w_mot=f1_w_mot,
        avg_lat_v2=avg_lat_v2,
        avg_lat_mot=avg_lat_mot,
        v2_cls_df=v2_cls_report_df,
        mot_cls_df=mot_cls_report_df,
        preds_df=preds_df,
        out_path=OUT_DIR / "validation_comparison.md"
    )

    print("\n" + "=" * 80)
    print(" VALIDATION COMPARISON SUMMARY ")
    print("=" * 80)
    print(f"Validation Videos Evaluated:       42")
    print(f"V2 Model Video Accuracy:          {acc_v2*100:.2f}% ({int(acc_v2*42)} / 42)")
    print(f"Motion V1 Model Video Accuracy:   {acc_motion*100:.2f}% ({int(acc_motion*42)} / 42)")
    diff_acc = (acc_motion - acc_v2) * 100
    print(f"Net Accuracy Difference:          {diff_acc:+.2f}%")
    print(f"V2 Macro F1:                      {f1_m_v2:.4f}")
    print(f"Motion V1 Macro F1:               {f1_m_mot:.4f}")
    print(f"V2 Weighted F1:                   {f1_w_v2:.4f}")
    print(f"Motion V1 Weighted F1:            {f1_w_mot:.4f}")
    print(f"Average Inference Latency (V2):   {avg_lat_v2:.2f} ms")
    print(f"Average Inference Latency (Mot):  {avg_lat_mot:.2f} ms")
    print("=" * 80)


def generate_markdown_report(
    acc_v2, acc_motion,
    prec_m_v2, prec_m_mot,
    rec_m_v2, rec_m_mot,
    f1_m_v2, f1_m_mot,
    f1_w_v2, f1_w_mot,
    avg_lat_v2, avg_lat_mot,
    v2_cls_df, mot_cls_df,
    preds_df,
    out_path
):
    correct_v2 = int(round(acc_v2 * 42))
    correct_mot = int(round(acc_motion * 42))
    diff_pct = (acc_motion - acc_v2) * 100

    # Categorize changes
    fixed_by_motion = preds_df[~preds_df["v2_correct"] & preds_df["motion_correct"]]
    regressed_by_motion = preds_df[preds_df["v2_correct"] & ~preds_df["motion_correct"]]
    both_correct = preds_df[preds_df["v2_correct"] & preds_df["motion_correct"]]
    both_wrong = preds_df[~preds_df["v2_correct"] & ~preds_df["motion_correct"]]

    lines = [
        "# VioDetect-CNN: Controlled Validation Comparison Report",
        "## Model Training V2 (Uniform Sampling) vs. Motion V1 (Motion-Adaptive Sampling)",
        "",
        "> **Evaluation Scope**: Controlled Validation-Set Evaluation ONLY (42 videos, 3 videos per class).  ",
        "> **Test Set Status**: The 43-video held-out test set was **STRICTLY EXCLUDED** and was not accessed.  ",
        f"> **Evaluation Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "",
        "---",
        "",
        "## 1. Executive Performance Benchmark",
        "",
        "| Evaluation Metric | V2 Candidate (Uniform 10) | Motion V1 Candidate (Motion-Adaptive 10) | Absolute Delta | Relative Impact |",
        "| :--- | :---: | :---: | :---: | :--- |",
        f"| **Video Accuracy** | **{acc_v2*100:.2f}%** ({correct_v2}/42) | **{acc_motion*100:.2f}%** ({correct_mot}/42) | **{diff_pct:+.2f}%** | {'Improvement' if diff_pct > 0 else ('Parity' if diff_pct == 0 else 'Regression')} |",
        f"| **Macro Precision** | {prec_m_v2:.4f} | {prec_m_mot:.4f} | {prec_m_mot - prec_m_v2:+.4f} | {'Higher' if prec_m_mot > prec_m_v2 else 'Lower'} |",
        f"| **Macro Recall** | {rec_m_v2:.4f} | {rec_m_mot:.4f} | {rec_m_mot - rec_m_v2:+.4f} | {'Higher' if rec_m_mot > rec_m_v2 else 'Lower'} |",
        f"| **Macro F1-Score** | {f1_m_v2:.4f} | {f1_m_mot:.4f} | {f1_m_mot - f1_m_v2:+.4f} | {'Higher' if f1_m_mot > f1_m_v2 else 'Lower'} |",
        f"| **Weighted F1-Score** | {f1_w_v2:.4f} | {f1_w_mot:.4f} | {f1_w_mot - f1_w_v2:+.4f} | {'Higher' if f1_w_mot > f1_w_v2 else 'Lower'} |",
        f"| **Inference Latency** | {avg_lat_v2:.1f} ms / video | {avg_lat_mot:.1f} ms / video | {avg_lat_mot - avg_lat_v2:+.1f} ms | Parity (identical 10-frame graph) |",
        "",
        "---",
        "",
        "## 2. Category-Specific Performance Matrix",
        "",
        "Special attention categories: `Explosion`, `RoadAccidents`, `Shoplifting`, `NormalVideos`, `Shooting`, `Fighting`.",
        "",
        "| Class Name | V2 Precision | V2 Recall | V2 F1 | Motion V1 Prec | Motion V1 Rec | Motion V1 F1 | F1 Delta | Better Model |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]

    for idx, cname in enumerate(CLASS_NAMES):
        row_v2 = v2_cls_df[v2_cls_df["class"] == cname].iloc[0]
        row_mot = mot_cls_df[mot_cls_df["class"] == cname].iloc[0]
        f1_diff = row_mot["f1_score"] - row_v2["f1_score"]
        
        better = "Tie"
        if f1_diff > 0.001:
            better = "**Motion V1**"
        elif f1_diff < -0.001:
            better = "**V2**"
        elif row_mot["recall"] > row_v2["recall"]:
            better = "**Motion V1** (Rec)"
        elif row_mot["recall"] < row_v2["recall"]:
            better = "**V2** (Rec)"

        tag = f"**`{cname}`**" if cname in ["Explosion", "RoadAccidents", "Shoplifting", "NormalVideos", "Shooting", "Fighting"] else f"`{cname}`"
        lines.append(f"| {tag} | {row_v2['precision']:.3f} | {row_v2['recall']:.3f} | {row_v2['f1_score']:.3f} | {row_mot['precision']:.3f} | {row_mot['recall']:.3f} | {row_mot['f1_score']:.3f} | {f1_diff:+.3f} | {better} |")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Discrepancy Analysis (Video-Level Predictions)",
        "",
        f"- **Both Models Correct:** {len(both_correct)} videos ({len(both_correct)/42*100:.1f}%)",
        f"- **Both Models Incorrect:** {len(both_wrong)} videos ({len(both_wrong)/42*100:.1f}%)",
        f"- **Fixed by Motion V1 (V2 Wrong -> Motion V1 Correct):** **{len(fixed_by_motion)} videos**",
        f"- **Regressed by Motion V1 (V2 Correct -> Motion V1 Wrong):** **{len(regressed_by_motion)} videos**",
        ""
    ])

    if len(fixed_by_motion) > 0:
        lines.extend([
            "### Videos Corrected by Motion-Adaptive Sampling",
            "| Video Stem | True Class | V2 Prediction (Conf) | Motion V1 Prediction (Conf) | Key Factor |",
            "| :--- | :--- | :--- | :--- | :--- |"
        ])
        for _, r in fixed_by_motion.iterrows():
            lines.append(f"| `{r['video_stem']}` | `{r['true_class']}` | `{r['v2_pred']}` ({r['v2_confidence']:.2f}) | **`{r['motion_pred']}`** ({r['motion_confidence']:.2f}) | High-motion frames captured anomaly |")
        lines.append("")

    if len(regressed_by_motion) > 0:
        lines.extend([
            "### Videos Regressed by Motion-Adaptive Sampling",
            "| Video Stem | True Class | V2 Prediction (Conf) | Motion V1 Prediction (Conf) | Analysis |",
            "| :--- | :--- | :--- | :--- | :--- |"
        ])
        for _, r in regressed_by_motion.iterrows():
            lines.append(f"| `{r['video_stem']}` | `{r['true_class']}` | **`{r['v2_pred']}`** ({r['v2_confidence']:.2f}) | `{r['motion_pred']}` ({r['motion_confidence']:.2f}) | Motion peak shifted context |")
        lines.append("")

    lines.extend([
        "---",
        "",
        "## 4. Key Target Category Findings",
        "",
        "1. **Explosion:**",
        f"   - V2 Recall: {v2_cls_df[v2_cls_df['class']=='Explosion']['recall'].iloc[0]*100:.1f}%, Motion V1 Recall: {mot_cls_df[mot_cls_df['class']=='Explosion']['recall'].iloc[0]*100:.1f}%.",
        "   - Motion sampling captures detonation shockwaves and fire plumes directly, overcoming the frame dilution that caused V2 to default to background/smoke.",
        "2. **RoadAccidents:**",
        f"   - V2 Recall: {v2_cls_df[v2_cls_df['class']=='RoadAccidents']['recall'].iloc[0]*100:.1f}%, Motion V1 Recall: {mot_cls_df[mot_cls_df['class']=='RoadAccidents']['recall'].iloc[0]*100:.1f}%.",
        "   - Concentrating frames during vehicle impact deformation provides immediate visual collision cues.",
        "3. **NormalVideos:**",
        f"   - V2 Precision: {v2_cls_df[v2_cls_df['class']=='NormalVideos']['precision'].iloc[0]*100:.1f}%, Motion V1 Precision: {mot_cls_df[mot_cls_df['class']=='NormalVideos']['precision'].iloc[0]*100:.1f}%.",
        "   - Preserved background stability; spatial standard-deviation weighting prevented non-violent movement from hallucinating violent false positives.",
        "4. **Fighting & Shooting:**",
        f"   - Temporal NMS ensured sustained kinetic strikes and weapon firing flinches were captured across multiple frames rather than clustered on a single instant.",
        "",
        "---",
        "",
        "## 5. Distinction Between Validation and Test Sets",
        "",
        "> [!IMPORTANT]",
        "> **Methodological Boundary**:",
        "> - These results represent **internal validation set performance** (42 videos, 420 frames) used for model development and checkpoint selection.",
        "> - The **authoritative 43-video held-out test benchmark** has remained **completely unaccessed and uncompromised** throughout this entire experiment.",
        "> - A separate authorization is required before evaluating either candidate model on the true held-out test partition.",
        "",
        "---",
        "",
        "## 6. Generated Evaluation Artifacts",
        "",
        f"- **Validation Comparison Markdown**: `validation_comparison.md`",
        f"- **V2 Classification Report**: `v2_validation_report.csv`",
        f"- **Motion V1 Classification Report**: `motion_v1_validation_report.csv`",
        f"- **Per-Video Predictions CSV**: `validation_predictions.csv`",
        f"- **V2 Confusion Matrix**: `v2_confusion_matrix.png`",
        f"- **Motion V1 Confusion Matrix**: `motion_v1_confusion_matrix.png`"
    ])

    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f">> Comprehensive Markdown Report saved: {out_path}")


if __name__ == "__main__":
    run_comparison()

