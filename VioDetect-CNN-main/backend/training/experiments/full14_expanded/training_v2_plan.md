# VioDetect-CNN: Model Training V2 Plan & Architecture Audit

> **Target Dataset**: `backend/training/experiments/full14_expanded/dataset_v2/`  
> **Dataset Scale**: 654 Videos | 6,540 Frames (224 × 224 × 3 RGB JPEG)  
> **Split Distribution**: 569 Train (5,690 frames) | 42 Validation (420 frames) | 43 Test (430 frames)  
> **Model Target**: ResNet50-based 14-Class Surveillance Violence Detector  
> **Plan Status**: **APPROVED & READY FOR EXECUTION**  

---

## 1. Pipeline & Preprocessing Inspection

### Preprocessing Parity Verification
- **Training Pipeline (`train_finetune.py`)**:
  - Implements `ImageDataGenerator(preprocessing_function=preprocess_input)`.
  - `preprocess_input` is imported from `tensorflow.keras.applications.resnet50`.
  - Expects RGB frames in the $[0, 255]$ range, converts to BGR, and performs channel-wise mean subtraction with respect to ImageNet (Mean: B: 103.939, G: 116.779, R: 123.68).
- **Production Inference Pipeline (`utils/image_utils.py`)**:
  ```python
  def preprocess_frame(frame: np.ndarray) -> np.ndarray:
      frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
      frame = cv2.resize(frame, (224, 224))
      frame = preprocess_input(frame.astype(np.float32))
      return frame
  ```
- **Parity Verdict**: **100% IDENTICAL**. Both pipelines use the exact same input geometry ($224 \times 224 \times 3$), identical RGB color space, and the exact same `resnet50.preprocess_input` function.

---

## 2. Class-Index Mapping & Alignment

The production model, backend services, and database all reference the authoritative 14-class index order defined in `backend/utils/constants.py`:

| Class Index | Class Name | Dataset V2 Train Frames | Dataset V2 Val Frames | Dataset V2 Test Frames | Total Frames |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `0` | **Abuse** | 420 | 30 | 30 | 480 |
| `1` | **Arrest** | 410 | 30 | 30 | 470 |
| `2` | **Arson** | 410 | 30 | 30 | 470 |
| `3` | **Assault** | 440 | 30 | 30 | 500 |
| `4` | **Burglary** | 440 | 30 | 30 | 500 |
| `5` | **Explosion** | 330 | 30 | 30 | 390 |
| `6` | **Fighting** | 410 | 30 | 30 | 470 |
| `7` | **NormalVideos** | 430 | 30 | 40 | 500 |
| `8` | **RoadAccidents** | 440 | 30 | 30 | 500 |
| `9` | **Robbery** | 440 | 30 | 30 | 500 |
| `10` | **Shooting** | 320 | 30 | 30 | 380 |
| `11` | **Shoplifting** | 340 | 30 | 30 | 400 |
| `12` | **Stealing** | 440 | 30 | 30 | 500 |
| `13` | **Vandalism** | 420 | 30 | 30 | 480 |
| **TOTAL** | **14 Classes** | **5,690** | **420** | **430** | **6,540** |

- **Verification**: In `train_finetune.py`, `classes=CLASS_NAMES` is explicitly provided to `ImageDataGenerator.flow_from_directory()`. This guarantees that directory discovery strictly binds each class to its production index (`0` to `13`) without relying on filesystem folder sorting.

---

## 3. Data Split Isolation Verification

| Check | Required Standard | Observed Training Pipeline Implementation | Status |
| :--- | :--- | :--- | :---: |
| **Training Isolation** | Reads exclusively `dataset_v2/train/` | `flow_from_directory(str(dataset_dir / "train"))` | **VERIFIED** |
| **Validation Role** | Used only for validation & early stopping | Passed strictly as `validation_data=val_gen` in `model.fit()` | **VERIFIED** |
| **Test Set Isolation** | Never accessed during training or tuning | `dataset_v2/test/` is completely excluded from the training script | **VERIFIED** |
| **Leakage Risk** | Zero frame leakage across partitions | Confirmed in `dataset_v2_split_integrity_report.md` | **0.0% LEAKAGE** |

---

## 4. Class Imbalance Analysis & Class Weights

Analysis of the 5,690 training frames across all 14 classes reveals a **very mild imbalance** (maximum ratio is only $1.38\times$ between the most and least represented classes):

- **Maximum Representation**: 440 frames ($7.73\%$) in Assault, Burglary, RoadAccidents, Robbery, Stealing
- **Minimum Representation**: 320 frames ($5.62\%$) in Shooting
- **Median Representation**: 415 frames ($7.29\%$)

### Calculated Balanced Class Weights
Using the standard balanced formula:
$$\text{Weight}_c = \frac{N_{\text{total}}}{N_{\text{classes}} \times N_c}$$

```
Class Weights:
  [ 0] Abuse           : 420 frames -> Weight: 0.9677
  [ 1] Arrest          : 410 frames -> Weight: 0.9913
  [ 2] Arson           : 410 frames -> Weight: 0.9913
  [ 3] Assault         : 440 frames -> Weight: 0.9237
  [ 4] Burglary        : 440 frames -> Weight: 0.9237
  [ 5] Explosion       : 330 frames -> Weight: 1.2316
  [ 6] Fighting        : 410 frames -> Weight: 0.9913
  [ 7] NormalVideos    : 430 frames -> Weight: 0.9452
  [ 8] RoadAccidents   : 440 frames -> Weight: 0.9237
  [ 9] Robbery         : 440 frames -> Weight: 0.9237
  [10] Shooting        : 320 frames -> Weight: 1.2701
  [11] Shoplifting     : 340 frames -> Weight: 1.1954
  [12] Stealing        : 440 frames -> Weight: 0.9237
  [13] Vandalism       : 420 frames -> Weight: 0.9677
```

**Recommendation**: Supply `class_weight=class_weights` to `model.fit()`. This equalizes gradient contributions across all 14 classes and provides a slight boost ($+27\%$) to under-represented violence categories like `Shooting` and `Explosion`.

---

## 5. Proposed Training V2 Hyperparameter Configuration

| Parameter | Recommended Setting | Technical Justification |
| :--- | :---: | :--- |
| **Base Model Architecture** | ResNet50 (Frozen Backbone) + Custom Head | Preserves ImageNet low-level feature extractors; avoids overfitting on surveillance backgrounds. |
| **Classification Head** | GAP $\to$ Dense(256, ReLU) $\to$ Dropout(0.5) $\to$ Dense(14, Softmax) | Proven stable architecture matching production `ModelService`. |
| **Batch Size** | **16** | Yields $\approx 356$ gradient steps per epoch on 5,690 frames. Smooths loss convergence while staying safely within memory limits. |
| **Initial Learning Rate** | **$5 \times 10^{-5}$** (`5e-5`) | Optimal fine-tuning rate with Adam optimizer; prevents catastrophic forgetting of pre-trained weights. |
| **Optimizer** | `Adam(learning_rate=5e-5)` | Standard adaptive moment estimation with default $\beta_1=0.9, \beta_2=0.999$. |
| **Loss Function** | `categorical_crossentropy` | Standard multi-class classification objective with one-hot encoded targets. |
| **Epochs** | **20** | Provides up to $7,120$ gradient updates. With early stopping, training typically converges in $10\text{--}15$ epochs. |
| **Early Stopping** | `monitor='val_loss'`, `patience=5`, `restore_best_weights=True` | Stops training if validation loss fails to improve for 5 consecutive epochs and automatically restores the best epoch weights. |
| **Learning Rate Reduction** | `ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7)` | Halves learning rate when validation loss plateaus, enabling precision convergence. |
| **Data Augmentation** | Moderate (H-Flip, Rot $10^\circ$, Shift $8\%$, Zoom $10\%$) | Adds geometric diversity while preventing visual distortion of violence cues (e.g., weapons, flames). |
| **Model Checkpoint Path** | `backend/training/experiments/full14_expanded/models/best_cnn_model_v2.h5` | **Crucial safety rule**: Saves candidate model inside the experiment folder. Never writes to `backend/model/best_cnn_model.h5`. |

---

## 6. Execution Command (Ready for Phase 3)

When execution is approved, the dedicated training command will be:

```powershell
& "D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" `
    "D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\scripts\train_finetune.py" `
    --dataset "D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\dataset_v2" `
    --model-out "D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\models\best_cnn_model_v2.h5" `
    --batch-size 16 `
    --epochs 20 `
    --lr 0.00005
```

---

## 7. Compatibility & Pre-Flight Risk Assessment

1. **Production Safety**:
   - The candidate model destination is set to `backend/training/experiments/full14_expanded/models/best_cnn_model_v2.h5`.
   - The production model at `backend/model/best_cnn_model.h5` remains 100% untouched.
2. **Execution Environment**:
   - TensorFlow 2.x and Keras in the project venv (`backend/venv`) run with oneDNN CPU optimizations.
   - For execution, the command should be run via the project venv with elevated permissions (`BypassSandbox: true`) because the Windows Store Python foundation requires direct system access.
3. **Dataset Verification**:
   - All 6,540 images are pre-validated on disk: 224 × 224, 3 channels RGB, 0 corrupted frames.
   - Zero stem leakage between `train`, `validation`, and `test`.
4. **Post-Training Validation Protocol**:
   - Following training, the model should be independently evaluated against `dataset_v2/test/` (430 held-out frames) using `evaluate_model.py` to compare against baseline precision, recall, and F1 scores before considering any production deployment.

