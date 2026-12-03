import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.applications.resnet50 import preprocess_input

# Add backend directory to sys.path
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService
from config import Config

TRAINING_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_DIR = TRAINING_DIR / "dataset"

MODEL_DIR = BASE_BACKEND / "model"
BASELINE_MODEL_PATH = MODEL_DIR / "best_cnn_model.h5"
DEFAULT_IMPROVED_MODEL_PATH = MODEL_DIR / "improved_cnn_model.h5"

def verify_dataset_ready(dataset_dir: Path) -> bool:
    """
    Verifies that the dataset has valid samples.
    Unlike the old version, this does NOT require all 14 classes.
    It discovers which classes are present and ensures at least one is there.
    """
    for split in ["train", "validation"]:
        split_path = dataset_dir / split
        if not split_path.exists():
            print(f"[DATASET CHECK FAILED] Split directory not found: {split_path}")
            return False
            
        # Discover present classes
        present_classes = [d for d in split_path.iterdir() if d.is_dir()]
        valid_classes = 0
        for class_dir in present_classes:
            if len(list(class_dir.glob("*.*"))) > 0:
                valid_classes += 1
                
        if valid_classes == 0:
            print(f"[DATASET CHECK FAILED] No classes with valid samples found in '{split}' split.")
            return False
            
    return True

def compute_class_weights(generator) -> dict:
    """Calculates balanced class weights from generator classes."""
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

def run_finetuning(
    dataset_dir: Path,
    model_out_path: Path,
    batch_size: int = 16,
    epochs: int = 15,
    lr: float = 5e-5,
    seed: int = 42,
    unfreeze_top: bool = False,
    enhance_aug: bool = False
):
    print("=" * 80)
    print("VioDetect-CNN 14-CLASS FINE-TUNING PIPELINE (FOCUSED SUBSET SUPPORT)")
    print(f"Timestamp:            {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Dataset Directory:    {dataset_dir}")
    print(f"Baseline Model:       {BASELINE_MODEL_PATH}")
    print(f"Output Model Save:    {model_out_path}")
    print(f"Batch Size:           {batch_size}")
    print(f"Learning Rate:        {lr}, Epochs: {epochs}")
    print("=" * 80)
    
    # 0. Safety Check
    if model_out_path.resolve() == BASELINE_MODEL_PATH.resolve():
        print("\n[FATAL ERROR]: Output model path cannot be the same as the baseline model.")
        print(f"Path: {model_out_path}")
        print("Aborting to protect the original production model.")
        sys.exit(1)

    # 1. Dataset Verification Check
    if not verify_dataset_ready(dataset_dir):
        print("\n[STRICT STOP]: Dataset verification failed.")
        sys.exit(1)

    # Set seeds for reproducibility
    np.random.seed(seed)
    tf.random.set_seed(seed)

    # 2. Data Generators
    # Train generator with moderate semantically safe augmentation
    if enhance_aug:
        print("Using ENHANCED data augmentation (rotation=15, shift=0.1, zoom=0.15, brightness=0.8-1.2)")
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            horizontal_flip=True,
            rotation_range=15,
            width_shift_range=0.10,
            height_shift_range=0.10,
            zoom_range=0.15,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )
    else:
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,
            horizontal_flip=True,
            rotation_range=10,
            width_shift_range=0.08,
            height_shift_range=0.08,
            zoom_range=0.10,
            fill_mode='nearest'
        )

    # Validation generator: NO augmentation
    val_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input
    )

    print("\nLoading training and validation datasets...")
    # CRITICAL: classes=CLASS_NAMES guarantees 14-class output even if only 5 are present
    train_gen = train_datagen.flow_from_directory(
        str(dataset_dir / "train"),
        target_size=(224, 224),
        batch_size=batch_size,
        classes=CLASS_NAMES,
        class_mode='categorical',
        shuffle=True,
        seed=seed
    )

    val_gen = val_datagen.flow_from_directory(
        str(dataset_dir / "validation"),
        target_size=(224, 224),
        batch_size=batch_size,
        classes=CLASS_NAMES,
        class_mode='categorical',
        shuffle=False
    )

    # Verify class ordering aligns 100% with CLASS_NAMES
    print("\nVerified Class Index Alignment (All 14 classes forced):")
    for name, idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
        print(f"  Index {idx:2d} -> {name}")
        assert CLASS_NAMES[idx] == name, f"Mismatch at index {idx}: {CLASS_NAMES[idx]} vs {name}"

    # Calculate class weights
    class_weights = compute_class_weights(train_gen)
    print("\nCalculated Balanced Class Weights:")
    for idx, w in class_weights.items():
        print(f"  {CLASS_NAMES[idx]:16s}: {w:.4f}")

    # 3. Load baseline model
    print(f"\nLoading baseline model structure and weights from {BASELINE_MODEL_PATH}...")
    model_service = ModelService()
    model = model_service._model

    # 4. Freezing Backbone, Training Classification Head
    print("\n--- STAGE 1: Freezing Backbone, Training Classification Head ---")
    
    # First, freeze ALL layers (this safely covers all flattened ResNet50 layers)
    for layer in model.layers:
        layer.trainable = False
        
    # Second, unfreeze ONLY the custom classification head layers we appended in ModelService
    head_keywords = ['dense', 'dropout', 'global_average_pooling2d']
    if unfreeze_top:
        head_keywords.append('conv5_block3')
        print("Unfreezing conv5_block3 of ResNet50 backbone for deep fine-tuning.")
        
    for layer in model.layers:
        if any(keyword in layer.name.lower() for keyword in head_keywords):
            layer.trainable = True

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    model.summary()

    callbacks = [
        EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7, verbose=1),
        ModelCheckpoint(filepath=str(model_out_path), monitor='val_loss', save_best_only=True, verbose=1)
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        class_weight=class_weights,
        callbacks=callbacks
    )

    print(f"\nFine-tuning completed. Candidate model safely saved to: {model_out_path}")
    print(f"Original baseline model preserved untouched at: {BASELINE_MODEL_PATH}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="14-class CNN fine-tuning pipeline")
    parser.add_argument("--dataset", type=str, default=str(DEFAULT_DATASET_DIR), help="Path to dataset root")
    parser.add_argument("--model-out", type=str, default=str(DEFAULT_IMPROVED_MODEL_PATH), help="Path to save the fine-tuned model")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--unfreeze-top", action="store_true", help="Unfreeze the top convolution block of ResNet50")
    parser.add_argument("--enhance-aug", action="store_true", help="Use enhanced data augmentation")
    args = parser.parse_args()

    # Ensure parent directory of model_out exists
    model_out_path = Path(args.model_out)
    model_out_path.parent.mkdir(parents=True, exist_ok=True)

    run_finetuning(
        dataset_dir=Path(args.dataset),
        model_out_path=model_out_path,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        unfreeze_top=args.unfreeze_top,
        enhance_aug=args.enhance_aug
    )

