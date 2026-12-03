import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, List
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input

# Add backend directory to sys.path
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES
from services.video_service import VideoService
from services.model_service import ModelService

TRAINING_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = TRAINING_DIR / "dataset"
RESULTS_DIR = TRAINING_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

def evaluate_test_set(model, model_name: str, batch_size: int = 16) -> Dict[str, Any]:
    """Runs full 14-class evaluation on the test dataset split."""
    test_dir = DATASET_DIR / "test"
    
    # Check if test set is populated
    total_test_files = sum(len(list((test_dir / c).glob("*.*"))) for c in CLASS_NAMES if (test_dir / c).exists())
    if total_test_files == 0:
        print("\n[EVALUATION NOTICE]: Test dataset contains 0 samples. Cannot run batch test evaluation.")
        return {}

    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_gen = test_datagen.flow_from_directory(
        str(test_dir),
        target_size=(224, 224),
        batch_size=batch_size,
        classes=CLASS_NAMES,
        class_mode='categorical',
        shuffle=False
    )

    y_true = test_gen.classes
    steps = int(np.ceil(len(y_true) / batch_size))
    preds = model.predict(test_gen, steps=steps, verbose=1)
    y_pred = np.argmax(preds, axis=1)

    n_classes = len(CLASS_NAMES)
    conf_matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        conf_matrix[t, p] += 1

    per_class_metrics = {}
    precisions, recalls, f1s, supports = [], [], [], []

    for i, c in enumerate(CLASS_NAMES):
        tp = conf_matrix[i, i]
        fp = np.sum(conf_matrix[:, i]) - tp
        fn = np.sum(conf_matrix[i, :]) - tp
        support = np.sum(conf_matrix[i, :])

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        precisions.append(prec)
        recalls.append(rec)
        f1s.append(f1)
        supports.append(support)

        per_class_metrics[c] = {
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "support": int(support),
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn)
        }

    total_samples = len(y_true)
    overall_acc = float(np.sum(np.diag(conf_matrix)) / total_samples) if total_samples > 0 else 0.0
    macro_prec = float(np.mean(precisions))
    macro_rec = float(np.mean(recalls))
    macro_f1 = float(np.mean(f1s))
    
    total_supp = sum(supports)
    weighted_prec = float(sum(p * s for p, s in zip(precisions, supports)) / total_supp) if total_supp > 0 else 0.0
    weighted_rec = float(sum(r * s for r, s in zip(recalls, supports)) / total_supp) if total_supp > 0 else 0.0
    weighted_f1 = float(sum(f * s for f, s in zip(f1s, supports)) / total_supp) if total_supp > 0 else 0.0

    report = {
        "model_name": model_name,
        "total_test_samples": total_samples,
        "overall_accuracy": round(overall_acc, 4),
        "macro_precision": round(macro_prec, 4),
        "macro_recall": round(macro_rec, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_precision": round(weighted_prec, 4),
        "weighted_recall": round(weighted_rec, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class": per_class_metrics,
        "confusion_matrix": conf_matrix.tolist()
    }

    # Print summary
    print("\n" + "=" * 80)
    print(f"EVALUATION RESULTS: {model_name}")
    print("=" * 80)
    print(f"Overall Accuracy:   {overall_acc*100:.2f}%")
    print(f"Macro Precision:    {macro_prec:.4f}")
    print(f"Macro Recall:       {macro_rec:.4f}")
    print(f"Macro F1:           {macro_f1:.4f}")
    print(f"Weighted F1:        {weighted_f1:.4f}")
    print("-" * 80)
    print("{:<16} | {:<10} | {:<10} | {:<10} | {:<8}".format(
        "Class", "Precision", "Recall", "F1-Score", "Support"
    ))
    print("-" * 80)
    for c, m in per_class_metrics.items():
        print("{:<16} | {:<10.4f} | {:<10.4f} | {:<10.4f} | {:<8d}".format(
            c, m["precision"], m["recall"], m["f1_score"], m["support"]
        ))
    print("=" * 80)

    # Save to results
    out_file = RESULTS_DIR / f"eval_{model_name}.json"
    with open(out_file, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"Saved evaluation metrics to: {out_file}")

    return report

def test_single_video(model, video_path: str):
    """Runs single-video inference, shows 30 sampled frames & full 14-class probabilities."""
    print("\n" + "=" * 80)
    print(f"REAL-WORLD VIDEO TEST: {video_path}")
    print("=" * 80)
    
    if not os.path.exists(video_path):
        print(f"Error: Video file does not exist: {video_path}")
        return

    frames = VideoService.extract_frames(video_path, num_frames_to_extract=30)
    frames_arr = np.array(frames)
    preds = model.predict(frames_arr, verbose=0)
    
    frame_winners = [CLASS_NAMES[np.argmax(p)] for p in preds]
    avg_preds = np.mean(preds, axis=0)
    
    print("\nPer-Frame Winners (30 frames):")
    for i, w in enumerate(frame_winners):
        print(f"  Frame {i+1:2d}: {w}")

    print("\nFull 14-Class Average Probability Distribution:")
    for idx, name in enumerate(CLASS_NAMES):
        prob = avg_preds[idx]
        bar = "#" * int(prob * 40)
        print(f"  {name:16s}: {prob*100:5.2f}%  | {bar}")

    winner_idx = np.argmax(avg_preds)
    winner_class = CLASS_NAMES[winner_idx]
    confidence = float(avg_preds[winner_idx])
    primary = "Non-Violent" if winner_class == "NormalVideos" else "Violent"

    print("-" * 80)
    print(f"Predicted Category: {winner_class}")
    print(f"Primary Prediction: {primary}")
    print(f"Confidence Score:   {confidence*100:.2f}%")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(description="Evaluate 14-class CNN models")
    parser.add_argument("--model-path", type=str, default=str(BASE_BACKEND / "model" / "best_cnn_model.h5"))
    parser.add_argument("--model-name", type=str, default="best_cnn_model")
    parser.add_argument("--video", type=str, default="", help="Optional video path to test")
    args = parser.parse_args()

    # Build and load model architecture
    model_service = ModelService()
    model = model_service._build_model()
    model.load_weights(args.model_path)

    if args.video:
        test_single_video(model, args.video)
    else:
        evaluate_test_set(model, args.model_name)

if __name__ == "__main__":
    main()
