"""
train_gru.py
============
Isolated Bidirectional GRU training pipeline for temporal_gru_v1.
Trains a temporal head on frozen 2048-D ResNet50 sequence features.

STRICT SAFETY CONSTRAINTS:
- Only reads verified cached features in cached_features/ (train: 195, val: 42).
- Zero interaction with production model weights best_cnn_model.h5.
- Test set (43 videos) is strictly excluded and untouched.
- Saves all artifacts under results/.
"""

import os
import sys
import json
import random
import time
from pathlib import Path
from datetime import datetime
import numpy as np

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

# 1. Reproducible Random Seeds
SEED = 42
os.environ['PYTHONHASHSEED'] = str(SEED)
os.environ['TF_DETERMINISTIC_OPS'] = '1'
random.seed(SEED)
np.random.seed(SEED)

import tensorflow as tf
tf.random.set_seed(SEED)

from tensorflow.keras.layers import Input, Bidirectional, GRU, Dropout, Dense
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES

RESULTS_DIR = SCRIPT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BEST_MODEL_PATH = RESULTS_DIR / "best_temporal_gru_model.keras"
BEST_MODEL_H5_PATH = RESULTS_DIR / "best_temporal_gru_model.h5"
HISTORY_PATH = RESULTS_DIR / "training_history.json"
VAL_REPORT_PATH = RESULTS_DIR / "validation_report.json"
MANIFEST_PATH = SCRIPT_DIR / "manifest.json"

PROD_MODEL = BACKEND_DIR / "model" / "best_cnn_model.h5"
BACKUP_MODEL = BACKEND_DIR / "model" / "best_cnn_model_backup_before_full14_v1.h5"

def verify_safety():
    if not PROD_MODEL.exists():
        raise FileNotFoundError(f"Production model missing: {PROD_MODEL}")
    if not BACKUP_MODEL.exists():
        raise FileNotFoundError(f"Backup model missing: {BACKUP_MODEL}")
    print("[SAFETY CHECK] Production model and backup confirmed intact.")

def load_data():
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    records = manifest["records"]
    
    train_records = [r for r in records if r["split"] == "train" and r["status"] in ("SUCCESS", "CACHED")]
    val_records = [r for r in records if r["split"] == "validation" and r["status"] in ("SUCCESS", "CACHED")]
    test_records = [r for r in records if r["split"] == "test" and r["status"] in ("SUCCESS", "CACHED")]

    print(f"\n[Data Manifest Resolution]")
    print(f"  Train records:      {len(train_records)}")
    print(f"  Validation records: {len(val_records)}")
    print(f"  Test records:       {len(test_records)} (held out - untouched)")

    if len(train_records) != 195:
        raise ValueError(f"Expected 195 train records, found {len(train_records)}")
    if len(val_records) != 42:
        raise ValueError(f"Expected 42 validation records, found {len(val_records)}")

    # Load arrays
    def load_split(split_recs):
        X = []
        y = []
        stems = []
        for r in split_recs:
            fpath = SCRIPT_DIR / r["output_path"]
            feats = np.load(fpath)
            assert feats.shape == (30, 2048), f"Unexpected shape {feats.shape} in {fpath}"
            assert np.all(np.isfinite(feats)), f"Non-finite values in {fpath}"
            assert r["class"] == CLASS_NAMES[r["class_index"]], f"Class index mismatch in {r}"
            X.append(feats)
            y.append(r["class_index"])
            stems.append(r["stem"])
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.int32), stems

    X_train, y_train, train_stems = load_split(train_records)
    X_val, y_val, val_stems = load_split(val_records)

    # Cross-split stem leakage assert
    leakage = set(train_stems).intersection(set(val_stems))
    assert len(leakage) == 0, f"Critical leakage detected: {leakage}"

    print(f"\n[Loaded Feature Sequences]")
    print(f"  X_train shape: {X_train.shape}, y_train shape: {y_train.shape}")
    print(f"  X_val shape:   {X_val.shape}, y_val shape:   {y_val.shape}")
    print(f"  Total memory footprint for arrays: {(X_train.nbytes + X_val.nbytes) / (1024*1024):.2f} MB")

    return (X_train, y_train), (X_val, y_val)

def build_model():
    inputs = Input(shape=(30, 2048), name="video_temporal_sequence")
    # Bidirectional GRU with 64 units per direction (total 128 units)
    x = Bidirectional(
        GRU(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.0),
        name="bi_gru_64"
    )(inputs)
    x = Dropout(0.4, name="head_dropout")(x)
    outputs = Dense(14, activation="softmax", name="dense_14_softmax")(x)

    model = Model(inputs=inputs, outputs=outputs, name="Temporal_GRU_Classifier")
    optimizer = Adam(learning_rate=0.0005)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

def main():
    print("=" * 80)
    print("PHASE 3: BIDIRECTIONAL GRU TRAINING (temporal_gru_v1)")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)

    verify_safety()

    (X_train, y_train), (X_val, y_val) = load_data()

    # Compute balanced class weights for the slight 13 vs 14 imbalance (NormalVideos=13)
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weights_dict = {int(c): float(w) for c, w in zip(classes, weights)}
    print(f"\n[Class Weights (Balanced)]")
    for c_idx, w in class_weights_dict.items():
        print(f"  {CLASS_NAMES[c_idx]:<16}: {w:.4f}")

    print("\n[Step 2] Constructing Model Architecture...")
    model = build_model()
    model.summary()

    trainable_count = sum(p.numpy().size for p in model.trainable_variables)
    print(f"\nTotal Trainable Parameters: {trainable_count:,}")

    # Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            mode="min",
            patience=15,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(BEST_MODEL_PATH),
            monitor="val_loss",
            mode="min",
            save_best_only=True,
            verbose=1
        )
    ]

    print("\n[Step 3] Commencing GRU Training...")
    print("  Epochs: 60 (with patience=15 early stopping on val_loss)")
    print("  Batch size: 16")
    print("  Device: CPU")
    print("-" * 80)

    start_time = time.time()
    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=60,
        batch_size=16,
        class_weight=class_weights_dict,
        callbacks=callbacks,
        verbose=1
    )
    total_time = time.time() - start_time
    print("-" * 80)
    print(f"Training completed in {total_time:.2f} seconds.")

    # Save also in H5 format for universal compatibility
    model.save(str(BEST_MODEL_H5_PATH))

    # Evaluate best restored model
    print("\n[Step 4] Evaluating Best Model on Validation Set...")
    val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)

    val_preds_prob = model.predict(X_val, verbose=0)
    val_preds = np.argmax(val_preds_prob, axis=1)

    cls_report = classification_report(
        y_val,
        val_preds,
        target_names=CLASS_NAMES,
        labels=list(range(len(CLASS_NAMES))),
        output_dict=True,
        zero_division=0
    )
    cm = confusion_matrix(y_val, val_preds, labels=list(range(len(CLASS_NAMES))))

    # Best epoch identification
    val_loss_hist = history.history["val_loss"]
    best_epoch = int(np.argmin(val_loss_hist)) + 1
    best_val_loss = float(val_loss_hist[best_epoch - 1])
    best_val_acc = float(history.history["val_accuracy"][best_epoch - 1])

    print(f"\n[Training Summary]")
    print(f"  Best Epoch:           {best_epoch} / {len(val_loss_hist)}")
    print(f"  Best Validation Loss: {best_val_loss:.4f}")
    print(f"  Best Validation Acc:  {best_val_acc * 100:.2f}%")
    print(f"  Final Train Loss:     {train_loss:.4f}")
    print(f"  Final Train Acc:      {train_acc * 100:.2f}%")
    print(f"  Evaluated Val Loss:   {val_loss:.4f}")
    print(f"  Evaluated Val Acc:    {val_acc * 100:.2f}%")

    print("\n[Per-Class Validation Performance (Best Model)]")
    print(f"  {'Class':<16} | {'Precision':>9} | {'Recall':>9} | {'F1-Score':>9} | {'Support':>7}")
    print("  " + "-" * 60)
    for c in CLASS_NAMES:
        d = cls_report[c]
        print(f"  {c:<16} | {d['precision']:>9.2f} | {d['recall']:>9.2f} | {d['f1-score']:>9.2f} | {int(d['support']):>7}")
    print("  " + "-" * 60)
    macro_f1 = cls_report["macro avg"]["f1-score"]
    weighted_f1 = cls_report["weighted avg"]["f1-score"]
    print(f"  {'Macro Avg':<16} | {cls_report['macro avg']['precision']:>9.2f} | {cls_report['macro avg']['recall']:>9.2f} | {macro_f1:>9.2f} | {int(cls_report['macro avg']['support']):>7}")
    print(f"  {'Weighted Avg':<16} | {cls_report['weighted avg']['precision']:>9.2f} | {cls_report['weighted avg']['recall']:>9.2f} | {weighted_f1:>9.2f} | {int(cls_report['weighted avg']['support']):>7}")

    # Overfitting assessment
    overfitting_gap = train_acc - val_acc
    print(f"\n[Overfitting Diagnostics]")
    print(f"  Train-Val Accuracy Gap: {overfitting_gap * 100:.2f}%")
    if overfitting_gap > 0.40:
        print("  WARNING: Significant overfitting observed (Train acc substantially exceeds Val acc).")
    elif overfitting_gap > 0.20:
        print("  NOTE: Moderate generalization gap, expected given small dataset size.")
    else:
        print("  GOOD: Generalization gap is well-controlled.")

    # Save training history
    serializable_history = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "trained_at": datetime.now().isoformat(),
            "best_epoch": best_epoch,
            "total_epochs": len(val_loss_hist),
            "early_stopping": len(val_loss_hist) < 60,
            "trainable_parameters": trainable_count,
            "batch_size": 16,
            "learning_rate": 0.0005,
            "history": serializable_history
        }, f, indent=2)

    # Save validation report
    with open(VAL_REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "evaluated_at": datetime.now().isoformat(),
            "best_epoch": best_epoch,
            "train_loss": float(train_loss),
            "train_accuracy": float(train_acc),
            "val_loss": float(val_loss),
            "val_accuracy": float(val_acc),
            "macro_f1": float(macro_f1),
            "weighted_f1": float(weighted_f1),
            "classification_report": cls_report,
            "confusion_matrix": cm.tolist()
        }, f, indent=2)

    print(f"\nSaved Best Model (.keras): {BEST_MODEL_PATH}")
    print(f"Saved Best Model (.h5):    {BEST_MODEL_H5_PATH}")
    print(f"Saved History:             {HISTORY_PATH}")
    print(f"Saved Validation Report:   {VAL_REPORT_PATH}")

    # Final Safety verification
    verify_safety()
    print("\n" + "=" * 80)
    print("PHASE 3 TRAINING RUN SUCCESSFULLY FINISHED")
    print("=" * 80)

if __name__ == "__main__":
    main()
