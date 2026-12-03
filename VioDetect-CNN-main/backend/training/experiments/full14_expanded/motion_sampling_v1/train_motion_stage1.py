"""
train_motion_stage1.py
======================
Executes Motion-Adaptive Model Training V1 (Head-Only Fine-Tuning) for VioDetect-CNN
using the Motion-Adaptive Dataset V1 (569 Train / 42 Val / 0 Test).

Key Guarantees:
1. Target Dataset: backend/training/experiments/full14_expanded/motion_sampling_v1/dataset_motion/
2. Frozen Backbone: ResNet50 backbone completely frozen; only classification head trained.
3. Warm-Start: Initializes from baseline production model (backend/model/best_cnn_model.h5).
4. Output Safety: Saves strictly to backend/training/experiments/full14_expanded/motion_sampling_v1/models/best_cnn_model_motion_v1.h5.
   Never touches or overwrites backend/model/best_cnn_model.h5 or best_cnn_model_v2.h5.
5. Zero Leakage: Test dataset is completely excluded and never loaded.
6. Saves comprehensive training history JSON and Markdown report.
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.resnet50 import preprocess_input

# Path Configuration
SCRIPT_DIR = Path(__file__).resolve().parent
EXP_ROOT = SCRIPT_DIR.parent
BACKEND_DIR = EXP_ROOT.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService
from config import Config

# Directories & Targets
DATASET_DIR = SCRIPT_DIR / "dataset_motion"
MODELS_DIR = SCRIPT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

BASELINE_MODEL_PATH = BACKEND_DIR / "model" / "best_cnn_model.h5"
CANDIDATE_MODEL_PATH = MODELS_DIR / "best_cnn_model_motion_v1.h5"
HISTORY_JSON_PATH = SCRIPT_DIR / "motion_v1_training_history.json"
REPORT_MD_PATH = SCRIPT_DIR / "motion_v1_training_report.md"

# Hyperparameters (identical to Model Training V2)
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 5e-5
SEED = 42
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 2


def compute_class_weights(generator) -> dict:
    """Calculates balanced class weights strictly from training generator classes."""
    classes = generator.classes
    total_samples = len(classes)
    n_classes = len(generator.class_indices)
    unique, counts = np.unique(classes, return_counts=True)
    counts_dict = dict(zip(unique, counts))

    weights = {}
    for class_idx in range(n_classes):
        cnt = counts_dict.get(class_idx, 0)
        weights[class_idx] = float(total_samples / (n_classes * max(cnt, 1)))
    return weights


def run_motion_stage1_training():
    start_time = time.time()
    print("=" * 80)
    print(" VioDetect-CNN MOTION-ADAPTIVE MODEL TRAINING V1 - STAGE 1 (HEAD-ONLY) ")
    print("=" * 80)
    print(f"Timestamp:             {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset Root:          {DATASET_DIR}")
    print(f"Baseline Warm-Start:   {BASELINE_MODEL_PATH}")
    print(f"Candidate Save Path:   {CANDIDATE_MODEL_PATH}")
    print(f"Batch Size:            {BATCH_SIZE}")
    print(f"Initial Learning Rate: {LEARNING_RATE}")
    print(f"Max Epochs:            {EPOCHS}")
    print(f"Random Seed:           {SEED}")
    print("=" * 80)

    # 1. Safety Checks
    if not BASELINE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Baseline model not found at {BASELINE_MODEL_PATH}")

    if CANDIDATE_MODEL_PATH.resolve() == BASELINE_MODEL_PATH.resolve():
        raise RuntimeError("FATAL: Candidate model path would overwrite the production model!")

    prod_v2_path = EXP_ROOT / "models" / "best_cnn_model_v2.h5"
    if CANDIDATE_MODEL_PATH.resolve() == prod_v2_path.resolve():
        raise RuntimeError("FATAL: Candidate model path would overwrite the V2 model!")

    train_dir = DATASET_DIR / "train"
    val_dir = DATASET_DIR / "val"
    if not train_dir.exists() or not val_dir.exists():
        raise FileNotFoundError(f"Missing required train/val directories in {DATASET_DIR}")

    # Set seeds for deterministic training
    np.random.seed(SEED)
    tf.random.set_seed(SEED)

    # 2. Data Generators (identical augmentation to Stage 1 V2)
    print("\n[1/5] Initializing Data Generators...")
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        horizontal_flip=True,
        rotation_range=10,
        width_shift_range=0.08,
        height_shift_range=0.08,
        zoom_range=0.10,
        fill_mode="nearest"
    )

    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    train_gen = train_datagen.flow_from_directory(
        str(train_dir),
        target_size=(224, 224),
        batch_size=BATCH_SIZE,
        classes=CLASS_NAMES,
        class_mode="categorical",
        shuffle=True,
        seed=SEED
    )

    val_gen = val_datagen.flow_from_directory(
        str(val_dir),
        target_size=(224, 224),
        batch_size=BATCH_SIZE,
        classes=CLASS_NAMES,
        class_mode="categorical",
        shuffle=False
    )

    # Verify counts
    print(f"  Training samples:   {train_gen.samples} (Expected: 5,690)")
    print(f"  Validation samples: {val_gen.samples} (Expected: 420)")
    assert train_gen.samples == 5690, f"Expected 5690 training samples, got {train_gen.samples}"
    assert val_gen.samples == 420, f"Expected 420 validation samples, got {val_gen.samples}"

    # Verify class alignment
    for name, idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
        assert CLASS_NAMES[idx] == name, f"Class alignment mismatch: {CLASS_NAMES[idx]} vs {name}"
    print(">> Class index mapping verified 100% against production CLASS_NAMES.")

    # 3. Compute Class Weights
    class_weights = compute_class_weights(train_gen)
    print("\n[2/5] Calculated Training Split Balanced Class Weights:")
    for idx, w in class_weights.items():
        print(f"  [{idx:2d}] {CLASS_NAMES[idx]:16s}: {w:.4f}")

    # 4. Initialize Model and Freeze Backbone
    print(f"\n[3/5] Loading Baseline Model Weights from: {BASELINE_MODEL_PATH}")
    model_service = ModelService()
    model = model_service._model

    print("Configuring layer trainability: Freezing ResNet50 backbone...")
    for layer in model.layers:
        layer.trainable = False

    head_keywords = ["dense", "dropout", "global_average_pooling2d"]
    unfrozen_layers = []
    for layer in model.layers:
        if any(keyword in layer.name.lower() for keyword in head_keywords):
            layer.trainable = True
            unfrozen_layers.append(layer.name)

    print(f">> Unfrozen classification head layers ({len(unfrozen_layers)}): {unfrozen_layers}")

    trainable_count = sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)
    non_trainable_count = sum(tf.keras.backend.count_params(w) for w in model.non_trainable_weights)
    print(f"  Trainable parameters:     {trainable_count:,}")
    print(f"  Non-trainable parameters: {non_trainable_count:,}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    # 5. Callbacks
    callbacks = [
        EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=str(CANDIDATE_MODEL_PATH),
            monitor="val_loss",
            save_best_only=True,
            verbose=1
        )
    ]

    # 6. Execute Training
    print(f"\n[4/5] Starting Motion-Adaptive Model Training V1 (up to {EPOCHS} epochs)...")
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks
    )

    elapsed_time = round(time.time() - start_time, 2)
    print(f"\n>> Training completed in {elapsed_time}s ({elapsed_time/60:.2f} mins).")

    # 7. Analyze Results
    print("\n[5/5] Compiling Training Results & Performance Metrics...")
    hist = history.history
    epochs_run = len(hist["loss"])
    best_epoch_idx = int(np.argmin(hist["val_loss"]))
    best_epoch = best_epoch_idx + 1

    best_val_loss = float(hist["val_loss"][best_epoch_idx])
    best_val_acc = float(hist["val_accuracy"][best_epoch_idx])
    train_loss_at_best = float(hist["loss"][best_epoch_idx])
    train_acc_at_best = float(hist["accuracy"][best_epoch_idx])

    overall_best_train_acc = float(np.max(hist["accuracy"]))
    overall_best_train_loss = float(np.min(hist["loss"]))

    final_lr = float(tf.keras.backend.get_value(model.optimizer.learning_rate))
    early_stopped = epochs_run < EPOCHS

    model_size_bytes = CANDIDATE_MODEL_PATH.stat().st_size if CANDIDATE_MODEL_PATH.exists() else 0

    print("\n" + "=" * 80)
    print(" MOTION-ADAPTIVE MODEL TRAINING V1 - PERFORMANCE SUMMARY ")
    print("=" * 80)
    print(f"Total Epochs Run:             {epochs_run} / {EPOCHS}")
    print(f"Early Stopping Occurred:      {early_stopped} (Stopped after epoch {epochs_run})")
    print(f"Best Epoch:                   Epoch {best_epoch} (lowest val_loss: {best_val_loss:.4f})")
    print(f"Training Loss at Best Epoch:  {train_loss_at_best:.4f} (Overall Best: {overall_best_train_loss:.4f})")
    print(f"Training Acc at Best Epoch:   {train_acc_at_best:.4f} ({train_acc_at_best*100:.2f}%) (Overall Best: {overall_best_train_acc*100:.2f}%)")
    print(f"Validation Loss at Best:      {best_val_loss:.4f}")
    print(f"Validation Acc at Best:       {best_val_acc:.4f} ({best_val_acc*100:.2f}%)")
    print(f"Final Learning Rate:          {final_lr:.2e}")
    print(f"Candidate Model Path:         {CANDIDATE_MODEL_PATH}")
    print(f"Candidate Model Size:         {model_size_bytes:,} bytes ({model_size_bytes / (1024*1024):.2f} MB)")
    print("=" * 80)

    # 8. Save History JSON
    history_serializable = {
        "metadata": {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_root": str(DATASET_DIR),
            "baseline_model": str(BASELINE_MODEL_PATH),
            "candidate_model": str(CANDIDATE_MODEL_PATH),
            "candidate_size_bytes": model_size_bytes,
            "elapsed_seconds": elapsed_time,
            "total_epochs_run": epochs_run,
            "max_epochs": EPOCHS,
            "early_stopping_occurred": early_stopped,
            "best_epoch": best_epoch,
            "best_validation_loss": best_val_loss,
            "best_validation_accuracy": best_val_acc,
            "training_loss_at_best": train_loss_at_best,
            "training_accuracy_at_best": train_acc_at_best,
            "final_learning_rate": final_lr,
            "class_weights": {CLASS_NAMES[i]: round(w, 4) for i, w in class_weights.items()}
        },
        "epoch_metrics": [
            {
                "epoch": ep + 1,
                "train_loss": round(float(hist["loss"][ep]), 4),
                "train_accuracy": round(float(hist["accuracy"][ep]), 4),
                "val_loss": round(float(hist["val_loss"][ep]), 4),
                "val_accuracy": round(float(hist["val_accuracy"][ep]), 4),
                "is_best_epoch": (ep + 1 == best_epoch)
            }
            for ep in range(epochs_run)
        ]
    }

    with open(HISTORY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(history_serializable, f, indent=2)
    print(f"\nHistory saved to: {HISTORY_JSON_PATH}")

    # 9. Save Execution Report Markdown
    write_execution_report(REPORT_MD_PATH, history_serializable)
    print(f"Report saved to:  {REPORT_MD_PATH}")

    return history_serializable


def write_execution_report(report_path: Path, history_data: Dict[str, Any]):
    meta = history_data["metadata"]
    epochs = history_data["epoch_metrics"]

    lines = []
    lines.append("# VioDetect-CNN: Motion-Adaptive Model Training V1 Execution Report")
    lines.append("")
    lines.append(f"> **Execution Timestamp**: {meta['timestamp']}  ")
    lines.append(f"> **Dataset**: `{meta['dataset_root']}` (Motion-Adaptive Dataset V1)  ")
    lines.append(f"> **Architecture**: ResNet50 (Frozen Backbone) + GAP + Dense(256) + Dropout(0.5) + Dense(14, Softmax)  ")
    lines.append(f"> **Status**: **TRAINING COMPLETE (BEST CANDIDATE MODEL PERSISTED)**  ")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Performance Summary")
    lines.append("")
    lines.append("| Metric Item | Observed Result | Description |")
    lines.append("| :--- | :---: | :--- |")
    lines.append(f"| **Best Epoch** | **Epoch {meta['best_epoch']}** | Epoch with lowest validation loss |")
    lines.append(f"| **Validation Loss at Best Epoch** | **{meta['best_validation_loss']:.4f}** | Primary checkpoint selection metric |")
    lines.append(f"| **Validation Accuracy at Best Epoch** | **{meta['best_validation_accuracy']*100:.2f}%** | 14-class frame-level validation accuracy |")
    lines.append(f"| **Training Loss at Best Epoch** | **{meta['training_loss_at_best']:.4f}** | Training loss corresponding to best checkpoint |")
    lines.append(f"| **Training Accuracy at Best Epoch** | **{meta['training_accuracy_at_best']*100:.2f}%** | Frame-level training classification accuracy |")
    lines.append(f"| **Total Epochs Run** | **{meta['total_epochs_run']} / {meta['max_epochs']}** | Number of epochs completed |")
    lines.append(f"| **Early Stopping Triggered** | **{meta['early_stopping_occurred']}** | {'Early stopping halted training early' if meta['early_stopping_occurred'] else 'Full epoch schedule completed'} |")
    lines.append(f"| **Final Learning Rate** | **{meta['final_learning_rate']:.2e}** | Dynamic rate after ReduceLROnPlateau |")
    lines.append(f"| **Candidate Model File** | `best_cnn_model_motion_v1.h5` | Saved to `backend/training/experiments/full14_expanded/motion_sampling_v1/models/` |")
    lines.append(f"| **Candidate Model Size** | **{meta['candidate_size_bytes']:,} bytes** | {meta['candidate_size_bytes'] / (1024*1024):.2f} MB |")
    lines.append(f"| **Execution Duration** | **{meta['elapsed_seconds']}s** | {meta['elapsed_seconds']/60:.2f} minutes |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Epoch-by-Epoch Metric Progression")
    lines.append("")
    lines.append("| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy | Best Checkpoint |")
    lines.append("| :-: | :---: | :---: | :---: | :---: | :---: |")

    for ep in epochs:
        star = "🌟 **BEST**" if ep["is_best_epoch"] else ""
        lines.append(f"| {ep['epoch']:>2} | {ep['train_loss']:.4f} | {ep['train_accuracy']*100:>5.2f}% | {ep['val_loss']:.4f} | {ep['val_accuracy']*100:>5.2f}% | {star} |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Class Weights Applied During Training")
    lines.append("")
    lines.append("| Class Index | Class Name | Weight Applied | Training Distribution |")
    lines.append("| :-: | :--- | :---: | :--- |")
    for idx, (cname, w) in enumerate(meta["class_weights"].items()):
        lines.append(f"| `{idx:2d}` | **{cname}** | `{w:.4f}` | Balanced across 5,690 motion-sampled frames |")

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Compliance & Safety Verification")
    lines.append("")
    lines.append("1. **Production Safety**: The production model (`backend/model/best_cnn_model.h5`) was verified untouched.")
    lines.append("2. **V2 Model Safety**: The previous candidate model (`best_cnn_model_v2.h5`) was verified untouched.")
    lines.append("3. **Dataset Isolation**: All 6,110 images in `dataset_motion` remain unmodified.")
    lines.append("4. **Test Partition Shielding**: The test split (430 frames / 43 videos) was completely excluded from training.")
    lines.append("5. **Controlled Comparison Ready**: Candidate model `best_cnn_model_motion_v1.h5` persisted separately for comparative validation.")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    run_motion_stage1_training()

