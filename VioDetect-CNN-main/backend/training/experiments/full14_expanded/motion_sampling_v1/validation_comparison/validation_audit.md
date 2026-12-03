# Independent Read-Only Audit: V2 vs. Motion V1 Validation Comparison

**Audit Date:** 2026-11-02 17:41:30  
**Project:** VioDetect-CNN  
**Target Directory:** `backend/training/experiments/full14_expanded/motion_sampling_v1/validation_comparison/`  
**Audit Scope:** Read-only mathematical and data consistency verification of validation comparison artifacts.  
**Held-Out Test Set Boundary:** The 43-video held-out test partition was **strictly excluded and never accessed**.

---

## 1. Data Integrity & Prediction Count Verification

- **Predictions File Audited:** `validation_predictions.csv` (4,882 bytes)
- **Total Rows (Excluding Header):** Exactly **42 rows** (100% verified).
- **V2 Prediction Count:** Exactly **42 predictions** (100% verified).
- **Motion V1 Prediction Count:** Exactly **42 predictions** (100% verified).
- **Ground-Truth Consistency:** Exactly 14 distinct classes, each represented by exactly **3 videos** ($14 \times 3 = 42$).
- **Video Stem Matching:** Ground-truth class labels are identical for every video evaluated across both models.

---

## 2. Independent Metric Recalculation

All metrics were independently recalculated directly from the raw ground truth and predicted labels in `validation_predictions.csv`:

| Metric | Formula / Averaging | V2 Candidate (Uniform 10) | Motion V1 Candidate (Motion 10) | Exact Delta | Verification Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Video Accuracy** | $\frac{\text{Correct}}{\text{Total}}$ | **76.1905%** (32/42) | **76.1905%** (32/42) | +0.0000% | **Exact Match** |
| **Macro Precision** | $\frac{1}{14}\sum \text{Prec}_c$ | **0.809524** | **0.811905** | +0.002381 | **Exact Match** |
| **Macro Recall** | $\frac{1}{14}\sum \text{Rec}_c$ | **0.761905** | **0.761905** | +0.000000 | **Exact Match** |
| **Macro F1-Score** | $\frac{1}{14}\sum \text{F1}_c$ | **0.744898** | **0.742517** | -0.002381 | **Exact Match** |
| **Weighted F1-Score** | $\sum w_c \text{F1}_c$ | **0.744898** | **0.742517** | -0.002381 | **Exact Match** |

*Note: Because the validation set is perfectly balanced (3 videos per class, $w_c = \frac{3}{42} = \frac{1}{14}$), Weighted F1 is mathematically identical to Macro F1.*

---

## 3. Video-Level Agreement & Transition Breakdown

The 42 validation videos partition into the following transition categories:

| Transition Category | Count | Percentage | Verified Details |
| :--- | :---: | :---: | :--- |
| **Both Models Correct** | **32** | 76.19% | Models agreed and matched ground truth |
| **Both Models Incorrect** | **10** | 23.81% | Both models failed to classify ground truth |
| **Corrected by Motion V1** (V2 False $\to$ Mot True) | **0** | 0.00% | No video was newly fixed by Motion V1 |
| **Regressed by Motion V1** (V2 True $\to$ Mot False) | **0** | 0.00% | No video was broken by Motion V1 |
| **Identical Incorrect Predictions** | **8** | 19.05% | Both models predicted the identical false class |
| **Differing Predictions (Both Incorrect)** | **2** | 4.76% | Models predicted different incorrect classes |

---

## 4. Full Discrepancy Registry: Differing Model Predictions

Across all 42 videos, **only 2 videos** (4.76%) produced differing class predictions between V2 and Motion V1:

1. **`Burglary019_x264`**
   - **Ground Truth:** `Burglary`
   - **V2 Prediction:** `Robbery` (Confidence: 0.4247, Normal Score: 0.0030)
   - **Motion V1 Prediction:** `Vandalism` (Confidence: 0.2294, Normal Score: 0.0038)
   - **Status:** Both models incorrect.

2. **`Explosion020_x264`**
   - **Ground Truth:** `Explosion`
   - **V2 Prediction:** `Arson` (Confidence: 0.2517, Normal Score: 0.1036)
   - **Motion V1 Prediction:** `Stealing` (Confidence: 0.3374, Normal Score: 0.0161)
   - **Status:** Both models incorrect.

In the remaining **40 videos** (95.24%), V2 and Motion V1 predicted the exact same class.

---

## 5. Audit of Per-Class Metrics

Every per-class cell in `v2_validation_report.csv` and `motion_v1_validation_report.csv` was verified against raw counts derived from `validation_predictions.csv`:

### V2 Validation Report Verification

| Class | Support | TP | FP | FN | Calc Prec | Rep Prec | Calc Rec | Rep Rec | Calc F1 | Rep F1 | Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Abuse | 3 | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | None |
| Arrest | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| Arson | 3 | 2 | 1 | 1 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | None |
| Assault | 3 | 2 | 1 | 1 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | None |
| Burglary | 3 | 1 | 0 | 2 | 1.0000 | 1.0000 | 0.3333 | 0.3333 | 0.5000 | 0.5000 | None |
| Explosion | 3 | 1 | 0 | 2 | 1.0000 | 1.0000 | 0.3333 | 0.3333 | 0.5000 | 0.5000 | None |
| Fighting | 3 | 2 | 0 | 1 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | 0.8000 | 0.8000 | None |
| NormalVideos | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| RoadAccidents | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| Robbery | 3 | 3 | 3 | 0 | 0.5000 | 0.5000 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | None |
| Shooting | 3 | 2 | 0 | 1 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | 0.8000 | 0.8000 | None |
| Shoplifting | 3 | 1 | 1 | 2 | 0.5000 | 0.5000 | 0.3333 | 0.3333 | 0.4000 | 0.4000 | None |
| Stealing | 3 | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | None |
| Vandalism | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |

*Total V2 Discrepancies: 0*

### Motion V1 Validation Report Verification

| Class | Support | TP | FP | FN | Calc Prec | Rep Prec | Calc Rec | Rep Rec | Calc F1 | Rep F1 | Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Abuse | 3 | 3 | 0 | 0 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | None |
| Arrest | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| Arson | 3 | 2 | 0 | 1 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | 0.8000 | 0.8000 | None |
| Assault | 3 | 2 | 1 | 1 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | 0.6667 | None |
| Burglary | 3 | 1 | 0 | 2 | 1.0000 | 1.0000 | 0.3333 | 0.3333 | 0.5000 | 0.5000 | None |
| Explosion | 3 | 1 | 0 | 2 | 1.0000 | 1.0000 | 0.3333 | 0.3333 | 0.5000 | 0.5000 | None |
| Fighting | 3 | 2 | 0 | 1 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | 0.8000 | 0.8000 | None |
| NormalVideos | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| RoadAccidents | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| Robbery | 3 | 3 | 2 | 0 | 0.6000 | 0.6000 | 1.0000 | 1.0000 | 0.7500 | 0.7500 | None |
| Shooting | 3 | 2 | 0 | 1 | 1.0000 | 1.0000 | 0.6667 | 0.6667 | 0.8000 | 0.8000 | None |
| Shoplifting | 3 | 1 | 1 | 2 | 0.5000 | 0.5000 | 0.3333 | 0.3333 | 0.4000 | 0.4000 | None |
| Stealing | 3 | 3 | 1 | 0 | 0.7500 | 0.7500 | 1.0000 | 1.0000 | 0.8571 | 0.8571 | None |
| Vandalism | 3 | 3 | 2 | 0 | 0.6000 | 0.6000 | 1.0000 | 1.0000 | 0.7500 | 0.7500 | None |

*Total Motion V1 Discrepancies: 0*

---

## 6. Confusion Matrix Verification

Independent confusion matrix calculation confirms:
- **V2 Diagonal (TPs):** `[3, 3, 2, 2, 1, 1, 2, 3, 3, 3, 2, 1, 3, 3]` $\to$ Sum = **32** (Accuracy = $32/42 = 76.19\%$).
- **Motion V1 Diagonal (TPs):** `[3, 3, 2, 2, 1, 1, 2, 3, 3, 3, 2, 1, 3, 3]` $\to$ Sum = **32** (Accuracy = $32/42 = 76.19\%$).
- **Off-Diagonal Distribution (10 Misclassifications):**
  - **Shared 8 Misclassifications:**
    - `Arson` $\to$ `Vandalism` (1)
    - `Assault` $\to$ `Arrest` (1)
    - `Burglary` $\to$ `NormalVideos` (1)
    - `Explosion` $\to$ `RoadAccidents` (1)
    - `Fighting` $\to$ `Shoplifting` (1)
    - `Shooting` $\to$ `Assault` (1)
    - `Shoplifting` $\to$ `Robbery` (2)
  - **Divergent Misclassifications (2):**
    - `Burglary019`: V2 predicted `Robbery` (1), Motion V1 predicted `Vandalism` (1).
    - `Explosion020`: V2 predicted `Arson` (1), Motion V1 predicted `Stealing` (1).

The generated heatmap images (`v2_confusion_matrix.png` and `motion_v1_confusion_matrix.png`) precisely reflect these exact cell counts.

---

## 7. Inconsistencies & Observations

1. **Typographical Label in `validation_comparison.md`:**
   - In Table 1, row 16, **Macro Recall** had an absolute delta of `+0.0000`, but its *Relative Impact* column was labeled `Lower` instead of `Parity`.
2. **Missing Granular Explanation of Metric Shifts:**
   - `validation_comparison.md` showed F1 changes in `Arson` (+0.133), `Robbery` (+0.083), `Stealing` (-0.143), and `Vandalism` (-0.107) without explicitly attributing them to the redistribution of false positives from the two differing error videos (`Burglary019_x264` and `Explosion020_x264`). The audit confirms that this was not due to newly acquired true positives, but purely a lateral shift in false positive assignments between negative classes.

---

## 8. Audit Conclusion

All numeric calculations in `validation_predictions.csv`, `v2_validation_report.csv`, and `motion_v1_validation_report.csv` are **100% mathematically correct and fully verified**. No model tampering or unauthorized dataset access occurred.

