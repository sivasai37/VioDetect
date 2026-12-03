"""
evaluate_test.py
================
Offline evaluation script for the trained Bidirectional GRU model (temporal_gru_v1).
Evaluates performance on the 43 held-out test videos.

STRICT CONSTRAINTS:
- Held-out test set only (43 videos).
- Read-only evaluation against cached_features/test/.
- Does not modify production models, databases, or API routes.
"""

import sys
import json
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

RESULTS_DIR = SCRIPT_DIR / "results"
MODEL_PATH = RESULTS_DIR / "best_temporal_gru_model.keras"
MANIFEST_PATH = SCRIPT_DIR / "manifest.json"
TEST_REPORT_PATH = RESULTS_DIR / "test_evaluation_report.json"

def main():
    print("=" * 80)
    print("PHASE 4: HELD-OUT TEST EVALUATION (temporal_gru_v1)")
    print("=" * 80)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model checkpoint not found at: {MODEL_PATH}")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    test_records = [r for r in manifest["records"] if r["split"] == "test" and r["status"] in ("SUCCESS", "CACHED")]
    print(f"Loaded {len(test_records)} held-out test videos from manifest.")

    X_test = []
    y_test = []
    test_stems = []

    for r in test_records:
        fpath = SCRIPT_DIR / r["output_path"]
        feats = np.load(fpath)
        X_test.append(feats)
        y_test.append(r["class_index"])
        test_stems.append(r["stem"])

    X_test = np.array(X_test, dtype=np.float32)
    y_test = np.array(y_test, dtype=np.int32)

    print(f"Loading trained GRU model from: {MODEL_PATH}")
    model = tf.keras.models.load_model(str(MODEL_PATH))

    loss, acc = model.evaluate(X_test, y_test, verbose=1)
    y_probs = model.predict(X_test, verbose=0)
    y_preds = np.argmax(y_probs, axis=1)

    cls_report = classification_report(
        y_test,
        y_preds,
        target_names=CLASS_NAMES,
        labels=list(range(len(CLASS_NAMES))),
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(y_test, y_preds, labels=list(range(len(CLASS_NAMES))))

    print("\n" + "=" * 80)
    print("TEST EVALUATION METRICS")
    print("=" * 80)
    print(f"Test Loss:     {loss:.4f}")
    print(f"Test Accuracy: {acc * 100:.2f}% ({int(acc * len(y_test))} / {len(y_test)} correct)")
    print(f"Macro F1:      {cls_report['macro avg']['f1-score']:.4f}")
    print(f"Weighted F1:   {cls_report['weighted avg']['f1-score']:.4f}")

    print("\n[Per-Class Test Performance]")
    print(f"  {'Class':<16} | {'Precision':>9} | {'Recall':>9} | {'F1-Score':>9} | {'Support':>7}")
    print("  " + "-" * 60)
    for c in CLASS_NAMES:
        d = cls_report[c]
        print(f"  {c:<16} | {d['precision']:>9.2f} | {d['recall']:>9.2f} | {d['f1-score']:>9.2f} | {int(d['support']):>7}")

    with open(TEST_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "test_loss": float(loss),
            "test_accuracy": float(acc),
            "macro_f1": float(cls_report['macro avg']['f1-score']),
            "weighted_f1": float(cls_report['weighted avg']['f1-score']),
            "classification_report": cls_report,
            "confusion_matrix": cm.tolist()
        }, f, indent=2)

    print(f"\nSaved test report to: {TEST_REPORT_PATH}")

if __name__ == "__main__":
    main()
