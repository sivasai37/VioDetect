import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

# Add backend directory to sys.path
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService

TARGET_CLASSES = ['Explosion', 'Fighting', 'NormalVideos', 'RoadAccidents', 'Shooting']
EVAL_CLASSES = TARGET_CLASSES + ['Other']

def get_predictions(model_path, test_gen):
    print(f"\nLoading model: {model_path}")
    model_service = ModelService()
    model = model_service._build_model()
    model.load_weights(model_path)
    
    test_gen.reset()
    filenames = test_gen.filenames
    
    steps = int(np.ceil(len(test_gen.classes) / test_gen.batch_size))
    preds = model.predict(test_gen, steps=steps, verbose=1)
    
    # Argmax over 14 outputs to get the predicted canonical class index
    y_pred_indices = np.argmax(preds, axis=1)
    y_pred_names = [CLASS_NAMES[idx] for idx in y_pred_indices]
    
    # Map predictions outside of the 5 focused classes to "Other"
    y_pred_eval = [name if name in TARGET_CLASSES else "Other" for name in y_pred_names]
    
    return y_pred_eval, filenames

def plot_confusion_matrix(y_true, y_pred, title, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=EVAL_CLASSES)
    
    # Plot as 6x6 to show if the model predicted "Other" for any of the 5 target classes
    plt.figure(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=EVAL_CLASSES, yticklabels=EVAL_CLASSES)
    plt.title(title)
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Evaluate 14-class CNN models on 5-class subset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_dir = Path(args.dataset) / "test"

    print(f"Loading test dataset from {test_dir}...")
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    # Enforce classes=CLASS_NAMES so true indices are 0-13 mapping
    test_gen = test_datagen.flow_from_directory(
        str(test_dir),
        target_size=(224, 224),
        batch_size=16,
        classes=CLASS_NAMES,
        class_mode='categorical',
        shuffle=False
    )
    
    y_true_indices = test_gen.classes
    y_true_names = [CLASS_NAMES[idx] for idx in y_true_indices]
    
    for name in y_true_names:
        if name not in TARGET_CLASSES:
            print(f"WARNING: Test set contains unexpected true class: {name}")

    y_pred_base, filenames = get_predictions(args.baseline, test_gen)
    y_pred_cand, _ = get_predictions(args.candidate, test_gen)

    print("\n--- Checking Media2.mp4 frames ---")
    media2_found = False
    for i, fname in enumerate(filenames):
        if "Media2" in fname:
            media2_found = True
            print(f"File: {fname:40s} | True: {y_true_names[i]:<15} | Base Pred: {y_pred_base[i]:<15} | Cand Pred: {y_pred_cand[i]:<15}")
    if not media2_found:
        print("No Media2.mp4 frames found in the test set.")

    def calculate_metrics(y_true, y_pred):
        acc = accuracy_score(y_true, y_pred)
        p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=TARGET_CLASSES, zero_division=0)
        
        per_class = {}
        for i, cls in enumerate(TARGET_CLASSES):
            per_class[cls] = {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1_score": float(f1[i]),
                "support": int(s[i])
            }
        
        return {
            "accuracy": float(acc),
            "macro_precision": float(np.mean(p)),
            "macro_recall": float(np.mean(r)),
            "macro_f1": float(np.mean(f1)),
            "per_class": per_class
        }

    metrics_base = calculate_metrics(y_true_names, y_pred_base)
    metrics_cand = calculate_metrics(y_true_names, y_pred_cand)

    plot_confusion_matrix(y_true_names, y_pred_base, "Baseline Model (14-Class)", str(out_dir / "confusion_matrix_baseline.png"))
    plot_confusion_matrix(y_true_names, y_pred_cand, "Candidate Model (Focused)", str(out_dir / "confusion_matrix_candidate.png"))

    md_content = f"# Baseline vs Candidate Evaluation Report\n\n"
    md_content += f"- **Test Dataset:** {test_dir}\n"
    md_content += f"- **Total Frames:** {len(y_true_names)}\n\n"

    md_content += f"## Overall Metrics\n\n"
    md_content += f"| Metric | Baseline | Candidate | Difference (Cand - Base) |\n"
    md_content += f"|---|---|---|---|\n"
    md_content += f"| Accuracy | {metrics_base['accuracy']:.4f} | {metrics_cand['accuracy']:.4f} | {(metrics_cand['accuracy'] - metrics_base['accuracy']):+.4f} |\n"
    md_content += f"| Macro F1 | {metrics_base['macro_f1']:.4f} | {metrics_cand['macro_f1']:.4f} | {(metrics_cand['macro_f1'] - metrics_base['macro_f1']):+.4f} |\n\n"

    md_content += f"## Per-Class F1-Score\n\n"
    md_content += f"| Class | Support | Baseline | Candidate | Difference |\n"
    md_content += f"|---|---|---|---|---|\n"
    for cls in TARGET_CLASSES:
        b_f1 = metrics_base['per_class'][cls]['f1_score']
        c_f1 = metrics_cand['per_class'][cls]['f1_score']
        diff = c_f1 - b_f1
        sup = metrics_base['per_class'][cls]['support']
        md_content += f"| {cls} | {sup} | {b_f1:.4f} | {c_f1:.4f} | {diff:+.4f} |\n"
        
    md_content += "\n## Analysis of NormalVideos False Positives\n\n"
    
    def count_fp(y_true, y_pred, true_cls, pred_cls):
        return sum(1 for t, p in zip(y_true, y_pred) if t == true_cls and p == pred_cls)
        
    nv_to_ra_base = count_fp(y_true_names, y_pred_base, "NormalVideos", "RoadAccidents")
    nv_to_ra_cand = count_fp(y_true_names, y_pred_cand, "NormalVideos", "RoadAccidents")
    
    md_content += f"- Baseline classified NormalVideos as RoadAccidents: **{nv_to_ra_base} times**\n"
    md_content += f"- Candidate classified NormalVideos as RoadAccidents: **{nv_to_ra_cand} times**\n"

    with open(out_dir / "baseline_vs_candidate_report.md", "w") as f:
        f.write(md_content)

    with open(out_dir / "baseline_vs_candidate_report.json", "w") as f:
        json.dump({
            "baseline": metrics_base,
            "candidate": metrics_cand
        }, f, indent=2)

    print(f"\nEvaluation complete. Reports saved to {out_dir}")

if __name__ == "__main__":
    main()
