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

BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService

def get_predictions(model_path, test_gen):
    print(f"\nLoading model: {model_path}")
    model_service = ModelService()
    model = model_service._build_model()
    model.load_weights(model_path)
    
    test_gen.reset()
    steps = int(np.ceil(len(test_gen.classes) / test_gen.batch_size))
    preds = model.predict(test_gen, steps=steps, verbose=1)
    
    y_pred_indices = np.argmax(preds, axis=1)
    y_pred_names = [CLASS_NAMES[idx] for idx in y_pred_indices]
    
    return y_pred_names

def plot_confusion_matrix(y_true, y_pred, title, out_path):
    cm = confusion_matrix(y_true, y_pred, labels=CLASS_NAMES)
    plt.figure(figsize=(14, 11))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title(title)
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

def count_confusion(y_true, y_pred, true_cls, pred_cls):
    return sum(1 for t, p in zip(y_true, y_pred) if t == true_cls and p == pred_cls)

def calculate_metrics(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    p, r, f1, s = precision_recall_fscore_support(y_true, y_pred, labels=CLASS_NAMES, zero_division=0)
    
    per_class = {}
    for i, cls in enumerate(CLASS_NAMES):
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

def main():
    parser = argparse.ArgumentParser(description="Evaluate three models on V2 test dataset")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--v1", required=True)
    parser.add_argument("--v2", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    test_dir = Path(args.dataset) / "test"

    print(f"Loading test dataset from {test_dir}...")
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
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
    
    y_pred_base = get_predictions(args.baseline, test_gen)
    y_pred_v1 = get_predictions(args.v1, test_gen)
    y_pred_v2 = get_predictions(args.v2, test_gen)

    metrics_base = calculate_metrics(y_true_names, y_pred_base)
    metrics_v1 = calculate_metrics(y_true_names, y_pred_v1)
    metrics_v2 = calculate_metrics(y_true_names, y_pred_v2)

    plot_confusion_matrix(y_true_names, y_pred_base, "Baseline Model", str(out_dir / "confusion_matrix_baseline_v2test.png"))
    plot_confusion_matrix(y_true_names, y_pred_v1, "Full14_v1 Model", str(out_dir / "confusion_matrix_v1_v2test.png"))
    plot_confusion_matrix(y_true_names, y_pred_v2, "Full14_v2 Model", str(out_dir / "confusion_matrix_v2_v2test.png"))

    md = f"# 3-Way Model Comparison Report\n\n"
    md += f"- **Test Dataset:** {test_dir}\n"
    md += f"- **Total Frames:** {len(y_true_names)}\n\n"

    md += "## Overall Metrics\n\n"
    md += "| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |\n"
    md += "|---|---|---|---|---|\n"
    md += f"| Baseline | {metrics_base['accuracy']:.4f} | {metrics_base['macro_precision']:.4f} | {metrics_base['macro_recall']:.4f} | {metrics_base['macro_f1']:.4f} |\n"
    md += f"| Full14_v1 | {metrics_v1['accuracy']:.4f} | {metrics_v1['macro_precision']:.4f} | {metrics_v1['macro_recall']:.4f} | {metrics_v1['macro_f1']:.4f} |\n"
    md += f"| Full14_v2 | {metrics_v2['accuracy']:.4f} | {metrics_v2['macro_precision']:.4f} | {metrics_v2['macro_recall']:.4f} | {metrics_v2['macro_f1']:.4f} |\n\n"

    md += "## Per-Class F1-Score Comparison\n\n"
    md += "| Class | Baseline F1 | Full14_v1 F1 | Full14_v2 F1 | Best Model |\n"
    md += "|---|---|---|---|---|\n"
    for cls in CLASS_NAMES:
        b_f1 = metrics_base['per_class'][cls]['f1_score']
        v1_f1 = metrics_v1['per_class'][cls]['f1_score']
        v2_f1 = metrics_v2['per_class'][cls]['f1_score']
        
        scores = {"Baseline": b_f1, "Full14_v1": v1_f1, "Full14_v2": v2_f1}
        best_name = max(scores, key=scores.get)
        if scores[best_name] == 0:
            best_name = "None"
            
        md += f"| {cls} | {b_f1:.4f} | {v1_f1:.4f} | {v2_f1:.4f} | **{best_name}** |\n"
        
    md += "\n## Key Confusion Pairs Analysis\n\n"
    
    pairs = [
        ("NormalVideos", "RoadAccidents"),
        ("RoadAccidents", "NormalVideos"),
        ("Explosion", "Arson"),
        ("Arson", "Explosion"),
        ("Fighting", "Assault"),
        ("Assault", "Fighting"),
        ("Shooting", "Explosion"),
        ("Explosion", "Shooting")
    ]
    
    md += "| True Class -> Predicted Class | Baseline Count | Full14_v1 Count | Full14_v2 Count |\n"
    md += "|---|---|---|---|\n"
    for t_cls, p_cls in pairs:
        b_cnt = count_confusion(y_true_names, y_pred_base, t_cls, p_cls)
        v1_cnt = count_confusion(y_true_names, y_pred_v1, t_cls, p_cls)
        v2_cnt = count_confusion(y_true_names, y_pred_v2, t_cls, p_cls)
        md += f"| {t_cls} -> {p_cls} | {b_cnt} | {v1_cnt} | {v2_cnt} |\n"

    with open(out_dir / "three_model_comparison.md", "w") as f:
        f.write(md)

    with open(out_dir / "three_model_comparison.json", "w") as f:
        json.dump({
            "baseline": metrics_base,
            "full14_v1": metrics_v1,
            "full14_v2": metrics_v2
        }, f, indent=2)

    print(f"\nEvaluation complete. Reports saved to {out_dir}")

if __name__ == "__main__":
    main()
