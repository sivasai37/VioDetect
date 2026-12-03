# VioDetect-CNN: Final Held-Out Test Evaluation Report

**Model Evaluated:** V2 Candidate (`best_cnn_model_v2.h5`)  
**Evaluation Date:** 2026-11-02 17:53:31  
**Evaluation Partition:** Held-Out Test Set (`dataset_v2/test/`)  
**Test Sample Size:** 43 videos (430 extracted frames, exactly 10 frames per video)  
**Inference Protocol:** ResNet50 `preprocess_input` + Top-3 Frame Probability Aggregation (`k=3`) + `NormalVideos` Override Threshold (`0.35`)  

---

## 1. Context & Methodological Disclosure

> [!IMPORTANT]
> **Reused Test Split Disclosure**:
> This evaluation uses the established held-out test split of 43 videos (3 videos for each of the 13 crime classes and 4 videos for `NormalVideos`).
> This exact test partition was previously used in the initial Model V2 benchmark comparison.
> This report documents the **official one-time final test results** for the V2 candidate model under frozen weights and identical production inference parameters.
> **No tuning, model selection, or hyperparameter searching was performed against this test set.**

---

## 2. Executive Performance Summary

| Metric | Production Baseline Model | V2 Candidate Model | Absolute Delta (V2 - Prod) | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| **Video-Level Accuracy** | **60.47%** (26 / 43) | **65.12%** (28 / 43) | **+4.65%** | **+7.69%** |
| **Macro Precision** | 61.51% (0.6151) | **64.17%** (0.6417) | **+2.66%** | **+4.32%** |
| **Macro Recall** | 60.71% (0.6071) | **64.88%** (0.6488) | **+4.17%** | **+6.86%** |
| **Macro F1-Score** | 58.66% (0.5866) | **60.53%** (0.6053) | **+1.87%** | **+3.18%** |
| **Weighted Precision** | - | **64.07%** (0.6407) | - | - |
| **Weighted Recall** | - | **65.12%** (0.6512) | - | - |
| **Weighted F1-Score** | 58.46% (0.5846) | **60.67%** (0.6067) | **+2.21%** | **+3.78%** |
| **Avg Video Latency** | 862.0 ms | **1935.8 ms** | +1073.8 ms | - |

---

## 3. Per-Class Performance Comparison

Comparison of per-class Precision, Recall, and F1 between Production Baseline and V2 Candidate:

| Class Name | Support | Prod Prec | Prod Rec | Prod F1 | V2 Prec | V2 Rec | V2 F1 | Delta F1 (V2 - Prod) | Outcome Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Abuse` | 3 | 100.0% | 100.0% | 100.0% | 75.0% | 100.0% | 85.7% | -14.3% | Worsened |
| `Arrest` | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | +0.0% | Unchanged |
| `Arson` | 3 | 42.9% | 100.0% | 60.0% | 50.0% | 100.0% | 66.7% | +6.7% | Improved |
| `Assault` | 3 | 75.0% | 100.0% | 85.7% | 60.0% | 100.0% | 75.0% | -10.7% | Worsened |
| `Burglary` | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | +0.0% | Unchanged |
| `Explosion` | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | +0.0% | Unchanged |
| `Fighting` | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | +0.0% | Unchanged |
| `NormalVideos` | 4 | 50.0% | 50.0% | 50.0% | 60.0% | 75.0% | 66.7% | +16.7% | Improved |
| `RoadAccidents` | 3 | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | +0.0% | Unchanged |
| `Robbery` | 3 | 50.0% | 66.7% | 57.1% | 60.0% | 100.0% | 75.0% | +17.9% | Improved |
| `Shooting` | 3 | 50.0% | 33.3% | 40.0% | 100.0% | 33.3% | 50.0% | +10.0% | Improved |
| `Shoplifting` | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | +0.0% | Unchanged |
| `Stealing` | 3 | 60.0% | 100.0% | 75.0% | 60.0% | 100.0% | 75.0% | +0.0% | Unchanged |
| `Vandalism` | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | +0.0% | Unchanged |

---

## 4. Misclassified Videos Registry

Exactly **15 of 43 videos** were misclassified by the V2 Candidate model (34.88% error rate):

| Video Stem | Ground Truth | V2 Prediction | Confidence | NormalVideos Score | Override Applied | Observed Root Cause |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| `Arrest007_x264` | `Arrest` | `Arson` | 0.2517 | 0.0998 | No | Visual/context ambiguity |
| `Burglary018_x264` | `Burglary` | `Stealing` | 0.8958 | 0.0096 | No | Visual/context ambiguity |
| `Explosion007_x264` | `Explosion` | `Arson` | 0.5578 | 0.0033 | No | Post-blast dust/debris or traffic scene confused with road accident/smoke |
| `Explosion011_x264` | `Explosion` | `NormalVideos` | 0.5193 | 0.5193 | No | Post-blast dust/debris or traffic scene confused with road accident/smoke |
| `Explosion019_x264` | `Explosion` | `NormalVideos` | 0.4171 | 0.4171 | No | Post-blast dust/debris or traffic scene confused with road accident/smoke |
| `Fighting018_x264` | `Fighting` | `Abuse` | 0.3260 | 0.0736 | No | Visual/context ambiguity |
| `Normal_Videos013_x264` | `NormalVideos` | `RoadAccidents` | 0.3104 | 0.1204 | No | Visual/context ambiguity |
| `RoadAccidents006_x264` | `RoadAccidents` | `Explosion` | 0.5268 | 0.0009 | No | Visual/context ambiguity |
| `RoadAccidents017_x264` | `RoadAccidents` | `Assault` | 0.3975 | 0.0088 | No | Visual/context ambiguity |
| `Shooting004_x264` | `Shooting` | `RoadAccidents` | 0.2555 | 0.0177 | No | Visual/context ambiguity |
| `Shooting008_x264` | `Shooting` | `Assault` | 0.2946 | 0.2477 | No | Close-quarters altercation visually dominated by grappling |
| `Shoplifting004_x264` | `Shoplifting` | `Robbery` | 0.6644 | 0.0441 | No | Stealth concealment occurs between sparse frames; confused with normal/theft |
| `Shoplifting013_x264` | `Shoplifting` | `Robbery` | 0.3866 | 0.0172 | No | Stealth concealment occurs between sparse frames; confused with normal/theft |
| `Shoplifting019_x264` | `Shoplifting` | `Arson` | 0.2919 | 0.0293 | No | Stealth concealment occurs between sparse frames; confused with normal/theft |
| `Vandalism015_x264` | `Vandalism` | `Stealing` | 0.2502 | 0.1494 | No | Visual/context ambiguity |

---

## 5. Most Frequently Confused Class Pairs

The off-diagonal confusion matrix identifies the primary error modes:

| True Class | Predicted Class | Misclassification Count | Error Pattern Analysis |
| :--- | :--- | :---: | :--- |
| `Explosion` | `NormalVideos` | **2** | Inter-class category similarity |
| `Shoplifting` | `Robbery` | **2** | Inter-class category similarity |
| `Arrest` | `Arson` | **1** | Inter-class category similarity |
| `Burglary` | `Stealing` | **1** | Inter-class category similarity |
| `Explosion` | `Arson` | **1** | Fire plumes and smoke billowing closely resemble arson structural fires |
| `Fighting` | `Abuse` | **1** | Inter-class category similarity |
| `NormalVideos` | `RoadAccidents` | **1** | Inter-class category similarity |
| `RoadAccidents` | `Explosion` | **1** | Inter-class category similarity |
| `RoadAccidents` | `Assault` | **1** | Inter-class category similarity |
| `Shooting` | `RoadAccidents` | **1** | Inter-class category similarity |
| `Shooting` | `Assault` | **1** | Inter-class category similarity |
| `Shoplifting` | `Arson` | **1** | Inter-class category similarity |
| `Vandalism` | `Stealing` | **1** | Inter-class category similarity |

---

## 6. Detailed Comparison: V2 Candidate vs. Production Baseline

1. **Overall Generalization Lift**:
   - V2 achieved **65.12% video accuracy**, outperforming the Production baseline (**60.47%**) by **+4.65%** absolute (+7.69% relative).
   - Macro F1 improved from **58.66% to 60.53%** (+1.87% absolute).
   - Weighted F1 improved from **58.46% to 60.67%** (+2.21% absolute).

2. **Key Improved Categories**:
   - **`NormalVideos`**: Precision rose to 60.0% and Recall to 75.0% (F1: **66.7% vs 50.0%**, +16.7%), demonstrating improved rejection of non-violent scenes.
   - **`Robbery`**: Recall reached 100.0% and F1 improved from **57.1% to 75.0%** (+17.9%).
   - **`Shooting`**: Precision reached 100.0% with F1 rising from **40.0% to 50.0%** (+10.0%).
   - **`Arson`**: Precision improved to 50.0% (F1: **66.7% vs 60.0%**, +6.7%).

3. **Persistent Failure Modes**:
   - **`Explosion`**: 0.0% Recall (0/3 detected). Short detonation transients are missed by uniform sampling or misclassified as `NormalVideos` (2 videos) and `Arson` (1 video).
   - **`Shoplifting`**: 0.0% Recall (0/3 detected). Subtle pocketing actions lack salient spatial cues, misclassified as `Robbery` (2 videos) and `Arson` (1 video).
   - **`Abuse` & `Assault`**: Experienced slight precision/F1 degradation due to false positives from grappling and arrest scenes.

---

## 7. Statistical Limitations of the Small Test Partition

> [!WARNING]
> **Sample Size Constraints**:
> 1. **High Metric Quantization**:
>    - For each of the 13 violent classes, support is exactly **$N = 3$ videos**.
>    - Therefore, each individual video misclassification swings class recall by **33.33 percentage points** ($1/3$).
>    - For `NormalVideos`, support is **$N = 4$ videos**, where each error shifts recall by **25.00 percentage points** ($1/4$).
> 2. **Confidence Intervals**:
>    - On a sample size of $N = 43$, the 95% Wilson score confidence interval for an observed accuracy of 65.12% is **[50.2%, 77.6%]**.
>    - While the +4.65% gain over Production is consistent across validation and test splits, small-sample statistical noise is significant.
> 3. **Reused Partition Caveat**:
>    - Because this 43-video partition has been evaluated across multiple iterations, it functions as a frozen benchmark control rather than an untouched out-of-domain test. Future work should establish a larger, novel benchmark split ($N \ge 200$) across varied lighting and surveillance cameras.

---

## 8. Artifact Verification

All generated deliverables have been verified and saved:
- **Comprehensive Report**: [`final_test_report.md`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/final_test_evaluation/final_test_report.md)
- **Predictions CSV**: [`final_test_predictions.csv`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/final_test_evaluation/final_test_predictions.csv)
- **Classification Report CSV**: [`final_classification_report.csv`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/final_test_evaluation/final_classification_report.csv)
- **Confusion Matrix Plot**: [`final_confusion_matrix.png`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/final_test_evaluation/final_confusion_matrix.png)
