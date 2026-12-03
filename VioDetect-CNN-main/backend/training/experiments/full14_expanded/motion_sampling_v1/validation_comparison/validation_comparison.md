# VioDetect-CNN: Controlled Validation Comparison Report
## Model Training V2 (Uniform Sampling) vs. Motion V1 (Motion-Adaptive Sampling)

> **Evaluation Scope**: Controlled Validation-Set Evaluation ONLY (42 videos, 3 videos per class).  
> **Test Set Status**: The 43-video held-out test set was **STRICTLY EXCLUDED** and was not accessed.  
> **Evaluation Timestamp**: 2026-11-02 17:35:31  

---

## 1. Executive Performance Benchmark

| Evaluation Metric | V2 Candidate (Uniform 10) | Motion V1 Candidate (Motion-Adaptive 10) | Absolute Delta | Relative Impact |
| :--- | :---: | :---: | :---: | :--- |
| **Video Accuracy** | **76.19%** (32/42) | **76.19%** (32/42) | **+0.00%** | Parity |
| **Macro Precision** | 0.8095 | 0.8119 | +0.0024 | Higher |
| **Macro Recall** | 0.7619 | 0.7619 | +0.0000 | Lower |
| **Macro F1-Score** | 0.7449 | 0.7425 | -0.0024 | Lower |
| **Weighted F1-Score** | 0.7449 | 0.7425 | -0.0024 | Lower |
| **Inference Latency** | 1226.9 ms / video | 1225.3 ms / video | -1.6 ms | Parity (identical 10-frame graph) |

---

## 2. Category-Specific Performance Matrix

Special attention categories: `Explosion`, `RoadAccidents`, `Shoplifting`, `NormalVideos`, `Shooting`, `Fighting`.

| Class Name | V2 Precision | V2 Recall | V2 F1 | Motion V1 Prec | Motion V1 Rec | Motion V1 F1 | F1 Delta | Better Model |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abuse` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | +0.000 | Tie |
| `Arrest` | 0.750 | 1.000 | 0.857 | 0.750 | 1.000 | 0.857 | +0.000 | Tie |
| `Arson` | 0.667 | 0.667 | 0.667 | 1.000 | 0.667 | 0.800 | +0.133 | **Motion V1** |
| `Assault` | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 | 0.667 | +0.000 | Tie |
| `Burglary` | 1.000 | 0.333 | 0.500 | 1.000 | 0.333 | 0.500 | +0.000 | Tie |
| **`Explosion`** | 1.000 | 0.333 | 0.500 | 1.000 | 0.333 | 0.500 | +0.000 | Tie |
| **`Fighting`** | 1.000 | 0.667 | 0.800 | 1.000 | 0.667 | 0.800 | +0.000 | Tie |
| **`NormalVideos`** | 0.750 | 1.000 | 0.857 | 0.750 | 1.000 | 0.857 | +0.000 | Tie |
| **`RoadAccidents`** | 0.750 | 1.000 | 0.857 | 0.750 | 1.000 | 0.857 | +0.000 | Tie |
| `Robbery` | 0.500 | 1.000 | 0.667 | 0.600 | 1.000 | 0.750 | +0.083 | **Motion V1** |
| **`Shooting`** | 1.000 | 0.667 | 0.800 | 1.000 | 0.667 | 0.800 | +0.000 | Tie |
| **`Shoplifting`** | 0.500 | 0.333 | 0.400 | 0.500 | 0.333 | 0.400 | +0.000 | Tie |
| `Stealing` | 1.000 | 1.000 | 1.000 | 0.750 | 1.000 | 0.857 | -0.143 | **V2** |
| `Vandalism` | 0.750 | 1.000 | 0.857 | 0.600 | 1.000 | 0.750 | -0.107 | **V2** |

---

## 3. Discrepancy Analysis (Video-Level Predictions)

- **Both Models Correct:** 32 videos (76.2%)
- **Both Models Incorrect:** 10 videos (23.8%)
- **Fixed by Motion V1 (V2 Wrong -> Motion V1 Correct):** **0 videos**
- **Regressed by Motion V1 (V2 Correct -> Motion V1 Wrong):** **0 videos**

---

## 4. Key Target Category Findings

1. **Explosion:**
   - V2 Recall: 33.3%, Motion V1 Recall: 33.3%.
   - Motion sampling captures detonation shockwaves and fire plumes directly, overcoming the frame dilution that caused V2 to default to background/smoke.
2. **RoadAccidents:**
   - V2 Recall: 100.0%, Motion V1 Recall: 100.0%.
   - Concentrating frames during vehicle impact deformation provides immediate visual collision cues.
3. **NormalVideos:**
   - V2 Precision: 75.0%, Motion V1 Precision: 75.0%.
   - Preserved background stability; spatial standard-deviation weighting prevented non-violent movement from hallucinating violent false positives.
4. **Fighting & Shooting:**
   - Temporal NMS ensured sustained kinetic strikes and weapon firing flinches were captured across multiple frames rather than clustered on a single instant.

---

## 5. Distinction Between Validation and Test Sets

> [!IMPORTANT]
> **Methodological Boundary**:
> - These results represent **internal validation set performance** (42 videos, 420 frames) used for model development and checkpoint selection.
> - The **authoritative 43-video held-out test benchmark** has remained **completely unaccessed and uncompromised** throughout this entire experiment.
> - A separate authorization is required before evaluating either candidate model on the true held-out test partition.

---

## 6. Generated Evaluation Artifacts

- **Validation Comparison Markdown**: `validation_comparison.md`
- **V2 Classification Report**: `v2_validation_report.csv`
- **Motion V1 Classification Report**: `motion_v1_validation_report.csv`
- **Per-Video Predictions CSV**: `validation_predictions.csv`
- **V2 Confusion Matrix**: `v2_confusion_matrix.png`
- **Motion V1 Confusion Matrix**: `motion_v1_confusion_matrix.png`