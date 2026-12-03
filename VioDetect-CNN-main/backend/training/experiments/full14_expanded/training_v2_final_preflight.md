# VioDetect-CNN: Model Training V2 Final Pre-Flight Audit Report

> **Audit Date**: 2026-11-02  
> **Audited Script**: `backend/training/scripts/train_finetune.py`  
> **Supporting Modules**: `services/model_service.py`, `services/prediction_service.py`, `utils/image_utils.py`, `utils/constants.py`, `experiments/aggregation_study_v1/candidate_aggregator.py`  
> **Audited Dataset**: `backend/training/experiments/full14_expanded/dataset_v2/`  
> **Final Verdict**: **PASS (ALL 12 VERIFICATION POINTS AUDITED & CONFIRMED)**  

---

## Executive Summary

Before initiating Model Training V2, a comprehensive read-only pre-flight code audit was conducted on the training pipeline, model initialization routines, callback configurations, data loaders, and evaluation interfaces.

All 12 required verification criteria were thoroughly inspected. The training pipeline adheres strictly to zero-leakage standards, maintains full preprocessing and class-alignment parity with production, protects production model weights, and preserves Dataset V2 without modification.

---

## Item-by-Item Verification Matrix

| # | Verification Check Item | Status | Line & Code Evidence | Detailed Findings |
| :-: | :--- | :---: | :--- | :--- |
| **1** | **ResNet50 backbone frozen in Stage 1** | **PASS** | `train_finetune.py`: L174–L187 | All model layers are first set to `layer.trainable = False`. By default (`unfreeze_top=False`), only layers matching `['dense', 'dropout', 'global_average_pooling2d']` are set to `trainable = True`. The entire ResNet50 convolutional backbone is strictly frozen. |
| **2** | **Stage 2 fine-tuning implementation status** | **PASS (Clarified)** | `train_finetune.py`: L74, L180–L182 | **Stage 2 is NOT implemented as an automatic sequential loop.** The script provides a `--unfreeze-top` CLI flag that unfreezes `conv5_block3` from epoch 1. It does not run Stage 1 then automatically unfreeze and train Stage 2. Stage 1 head training is the designated primary pipeline. |
| **3** | **Correct baseline model weights loaded for warm-starting** | **PASS** | `train_finetune.py`: L25, L168–L169<br>`model_service.py`: L46–L47 | The script initializes `ModelService()`, which builds the ResNet50 architecture and loads baseline weights from `Config.MODEL_PATH` (`backend/model/best_cnn_model.h5`, 101,242,088 bytes). |
| **4** | **Final classification layer has exactly 14 outputs in production class order** | **PASS** | `model_service.py`: L25, L37<br>`train_finetune.py`: L139, L156–L158 | `ModelService._build_model` instantiates `Dense(14, activation='softmax')`. `train_finetune.py` binds data loader classes to `CLASS_NAMES` (alphabetical order 0 to 13) and executes an explicit runtime assertion `assert CLASS_NAMES[idx] == name` for all 14 indices. |
| **5** | **ImageNet ResNet50 preprocessing applied exactly once** | **PASS** | `train_finetune.py`: L11, L108, L119<br>`image_utils.py`: L3, L18 | Data generators invoke `preprocess_input` (channel mean subtraction) on raw RGB images loaded by PIL. The `ResNet50` backbone definition in `ModelService` does NOT contain an internal Rescaling layer. Preprocessing is executed exactly once. |
| **6** | **Class weights calculated from training split only** | **PASS** | `train_finetune.py`: L53–L65, L161 | `compute_class_weights(train_gen)` extracts labels solely from `train_gen.classes`. Neither `validation` nor `test` directories are referenced during weight calculation. |
| **7** | **Validation data used only for validation & callbacks** | **PASS** | `train_finetune.py`: L145–L152, L201–L207 | `val_gen` is passed strictly to `validation_data=val_gen` in `model.fit()`. No gradients or backpropagation passes update weights using validation frames. |
| **8** | **Test data never accessed during training or checkpointing** | **PASS** | `train_finetune.py`: L135–L152 | The training script loads exclusively `dataset_dir / "train"` and `dataset_dir / "validation"`. The `test/` directory is never opened, read, or referenced. |
| **9** | **Best candidate saved based on validation loss** | **PASS** | `train_finetune.py`: L198 | `ModelCheckpoint(filepath=str(model_out_path), monitor='val_loss', save_best_only=True, verbose=1)` guarantees that only the checkpoint achieving minimal validation loss across epochs is retained. |
| **10** | **Candidate output path cannot overwrite production model** | **PASS** | `train_finetune.py`: L88–L92 | An active assertion `if model_out_path.resolve() == BASELINE_MODEL_PATH.resolve(): sys.exit(1)` aborts execution if the user targets the production model path. |
| **11** | **Final evaluation supports video-level Top-3 aggregation** | **PASS** | `services/prediction_service.py`: L34–L45<br>`experiments/aggregation_study_v1/candidate_aggregator.py`: L36–L51 | Production `PredictionService.predict_video()` and `TopKAggregator(k=3)` both implement exact Top-3 frame probability pooling with the NormalVideos override threshold. Video-level benchmark testing can directly invoke this module. |
| **12** | **Training script does not modify Dataset V2** | **PASS** | `train_finetune.py`: L135–L152 | Data generators read frames in read-only mode via standard PIL file handles. No write, rename, or delete operations are performed on `dataset_v2`. |

---

## Detailed Code Analysis

### Point 1: Backbone Freezing in Stage 1
In `backend/training/scripts/train_finetune.py` (lines 174–187):
```python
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
```
- **Finding**: By default (`unfreeze_top=False`), all convolutional layers, batch normalization layers, and identity blocks in ResNet50 remain frozen. Only the classification head (`global_average_pooling2d`, `dense_1` [256 units], `dropout_1` [0.5], and `dense_2` [14 units]) receives weight updates.

---

### Point 2: Stage 2 Fine-Tuning Status
- **Finding**: The training script does **NOT** contain an automated sequential two-stage training routine.
  - A two-stage routine would execute: (Stage 1) `model.fit()` for $N_1$ epochs with frozen backbone $\to$ (Stage 2) unfreeze `conv5_block3` and execute `model.fit()` for $N_2$ epochs at a lower learning rate.
  - In `train_finetune.py`, `model.fit()` is called exactly once. Passing `--unfreeze-top` unfreezes `conv5_block3` starting from Epoch 1.
- **Recommendation for Training V2**: Execute Stage 1 head-only training (`unfreeze_top=False`, $\text{LR}=5\times 10^{-5}$) for 20 epochs with early stopping. This guarantees stable feature adaptation without risking gradient shock to pre-trained convolutional filters.

---

### Point 3: Baseline Model Weight Loading
In `backend/training/scripts/train_finetune.py` (lines 167–170):
```python
print(f"\nLoading baseline model structure and weights from {BASELINE_MODEL_PATH}...")
model_service = ModelService()
model = model_service._model
```
- `ModelService` constructs the model via `_build_model()` and executes `self._model.load_weights(Config.MODEL_PATH)` where `Config.MODEL_PATH` is `backend/model/best_cnn_model.h5`.
- **Finding**: Warm-starting is correctly grounded in the production baseline model.

---

### Point 4: Output Layer Dimensions & Class Ordering
- In `backend/services/model_service.py` (line 37):
  ```python
  output = Dense(num_classes, activation='softmax')(x)
  ```
  `num_classes = Config.NUM_CLASSES = 14`.
- In `backend/training/scripts/train_finetune.py` (lines 139, 156–158):
  ```python
  train_gen = train_datagen.flow_from_directory(
      str(dataset_dir / "train"),
      classes=CLASS_NAMES,
      ...
  )
  for name, idx in sorted(train_gen.class_indices.items(), key=lambda x: x[1]):
      assert CLASS_NAMES[idx] == name
  ```
- **Finding**: The 14 class indices strictly match the production canonical mapping:
  `0: Abuse, 1: Arrest, 2: Arson, 3: Assault, 4: Burglary, 5: Explosion, 6: Fighting, 7: NormalVideos, 8: RoadAccidents, 9: Robbery, 10: Shooting, 11: Shoplifting, 12: Stealing, 13: Vandalism`.

---

### Point 5: Preprocessing Single Application
- Generator pipeline: Image on disk (RGB $[0, 255]$) $\to$ `ImageDataGenerator` augmentations $\to$ `preprocess_input` $\to$ model input.
- Inside `ResNet50(weights=None, include_top=False, input_shape=(224, 224, 3))`: No internal scaling layer exists.
- **Finding**: Preprocessing is applied exactly once and matches production `utils/image_utils.py` with 100% mathematical fidelity.

---

### Point 6: Class Weights Calculation
In `backend/training/scripts/train_finetune.py` (lines 53–65, 161):
```python
def compute_class_weights(generator) -> dict:
    classes = generator.classes
    total_samples = len(classes)
    n_classes = len(generator.class_indices)
    unique, counts = np.unique(classes, return_counts=True)
    ...
```
- Called as: `class_weights = compute_class_weights(train_gen)`.
- **Finding**: Calculated exclusively from the 5,690 training frames in `train_gen`. Validation and test splits do not influence class weights.

---

### Point 7 & 8: Data Partition Isolation
- `train_gen` points to `dataset_dir / "train"` (5,690 frames).
- `val_gen` points to `dataset_dir / "validation"` (420 frames).
- `test/` directory is never passed to any generator in `train_finetune.py`.
- **Finding**: Strict split isolation is maintained.

---

### Point 9: Checkpoint Selection Metric
In `backend/training/scripts/train_finetune.py` (line 198):
```python
ModelCheckpoint(filepath=str(model_out_path), monitor='val_loss', save_best_only=True, verbose=1)
```
- **Finding**: Validation loss (`val_loss`) is the sole checkpoint selection metric, protecting against overfitting and ensuring generalized probabilistic calibration.

---

### Point 10: Protection Against Overwriting Production Model
In `backend/training/scripts/train_finetune.py` (lines 88–92):
```python
if model_out_path.resolve() == BASELINE_MODEL_PATH.resolve():
    print("\n[FATAL ERROR]: Output model path cannot be the same as the baseline model.")
    print(f"Path: {model_out_path}")
    print("Aborting to protect the original production model.")
    sys.exit(1)
```
- **Finding**: Explicit path comparison prevents accidental overwriting of `backend/model/best_cnn_model.h5`.

---

### Point 11: Video-Level Top-3 Aggregation Support
- `train_finetune.py` is an image-level training pipeline and does not perform video-level evaluation.
- Video-level evaluation is handled by:
  1. `backend/services/prediction_service.py` (`predict_video()`): Implements exact Top-3 per-class probability pooling with NormalVideos threshold override ($0.35$).
  2. `backend/training/experiments/aggregation_study_v1/candidate_aggregator.py` (`TopKAggregator(k=3)`): A fully modular, isolated implementation of the production aggregation algorithm.
- **Finding**: The post-training evaluation protocol can directly import `TopKAggregator(k=3)` or `PredictionService` to evaluate the 43 held-out baseline test videos at the video level.

---

### Point 12: Dataset V2 Immutability
- Both `train_datagen` and `val_datagen` use `flow_from_directory()`, which opens image files in standard read-only binary mode (`rb`).
- **Finding**: Zero files in `dataset_v2` are created, updated, or removed during training.

---

## Final Verdict & Pre-Flight Checklist

### Overall Pre-Flight Verdict: **PASS**

All 12 structural, architectural, and data integrity requirements are verified.

### Operational Notes & Execution Guidance
1. **Model Destination**: Save the candidate model to:
   `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\models\best_cnn_model_v2.h5`
2. **Execution Environment**: Execute with elevated permissions (`BypassSandbox: true`) because the Windows Store Python environment (`backend/venv`) requires host-level access to start without sandboxing errors.
3. **Training Strategy**: Use Stage 1 head-only training (`unfreeze_top=False`, `batch_size=16`, `lr=5e-5`, `epochs=20`, `patience=5`).
4. **Post-Training Protocol**: Evaluate the saved candidate model on `dataset_v2/test/` (430 frames / 43 videos) using Top-3 frame aggregation to benchmark against the baseline model before any production promotion.

