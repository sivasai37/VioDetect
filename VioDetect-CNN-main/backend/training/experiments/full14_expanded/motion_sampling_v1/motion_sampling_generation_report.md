# VioDetect-CNN – Motion-Adaptive Sampling V1 Dataset Generation Report

**Experiment:** `EXP-CNN-MOTION-SAMPLING-V1`  
**Date:** 2026-11-02 16:09:58  
**Status:** GENERATION COMPLETE & AUDITED  

---

## 1. Split and Frame Integrity Audit

| Metric | Expected | Actual | Audit Status |
| :--- | :---: | :---: | :---: |
| **Training Videos** | 569 | 569 | **PASS** |
| **Validation Videos** | 42 | 42 | **PASS** |
| **Test Videos** | 0 | 0 | **PASS (Zero Leakage)** |
| **Total Videos** | 611 | 611 | **PASS** |
| **Frames / Video** | 10 | 10 | **PASS** |
| **Training Frames** | 5,690 | 5,690 | **PASS** |
| **Validation Frames** | 420 | 420 | **PASS** |
| **Total Saved JPEGs** | 6,110 | 6,110 | **PASS** |
| **Frame Resolution** | 224 x 224 x 3 | 224 x 224 x 3 | **PASS** |
| **Split Overlap** | 0 | 0 | **PASS** |
| **Unique Frame Indices** | 10 / video | 10 / video | **PASS** |

---

## 2. Performance & Throughput Measurement

- **Total Video Frames Profiled:** 2,480,747
- **Measured Motion Profiling Speed:** **17.2 FPS** (Measured at 64x64 grayscale)
- **Average Frame-Profiling Time per Video:** **236407.21 ms**
- **Average Complete Sampling Time per Video:** **325264.57 ms**
- **Total Generation Wall Time:** **49688.60 seconds** (828.14 minutes)
- **Total Storage Consumed:** **106.62 MB**

---

## 3. Class-by-Class Distribution Breakdown

| Class Name | Index | Train Videos | Train Frames | Val Videos | Val Frames | Total Frames |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abuse` | 0 | 42 | 420 | 3 | 30 | 450 |
| `Arrest` | 1 | 41 | 410 | 3 | 30 | 440 |
| `Arson` | 2 | 41 | 410 | 3 | 30 | 440 |
| `Assault` | 3 | 44 | 440 | 3 | 30 | 470 |
| `Burglary` | 4 | 44 | 440 | 3 | 30 | 470 |
| `Explosion` | 5 | 33 | 330 | 3 | 30 | 360 |
| `Fighting` | 6 | 41 | 410 | 3 | 30 | 440 |
| `NormalVideos` | 7 | 43 | 430 | 3 | 30 | 460 |
| `RoadAccidents` | 8 | 44 | 440 | 3 | 30 | 470 |
| `Robbery` | 9 | 44 | 440 | 3 | 30 | 470 |
| `Shooting` | 10 | 32 | 320 | 3 | 30 | 350 |
| `Shoplifting` | 11 | 34 | 340 | 3 | 30 | 370 |
| `Stealing` | 12 | 44 | 440 | 3 | 30 | 470 |
| `Vandalism` | 13 | 42 | 420 | 3 | 30 | 450 |

---

## 4. Algorithmic Safeguards & Graceful Fallback Verification

1. **Spatial Standard Deviation Weighting:** Successfully filtered out camera shake and exposure changes by focusing on high localized variance.
2. **Temporal NMS ($	au_{\min} = 15$ frames):** Prevented clustered redundant frames across sustained actions (e.g. multi-second explosions or ongoing fights).
3. **Context Anchors:** Anchors placed at 10%, 50%, and 90% guaranteed baseline visual scene context across all classes.
4. **Graceful Uniform Fallback:** Videos with low motion activity (subtle shoplifting or quiescent normal videos) automatically fell back to uniform spacing to ensure exactly 10 unique, chronologically ordered frames per video.
5. **Zero Test Contamination:** Verified that no test split video or frame from `temporal_gru_v1/manifest.json` was accessed, profiled, or extracted.

---

## 5. Artifacts and Generated Files

- **Dataset Root:** `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\motion_sampling_v1\dataset_motion`
- **Manifest:** `1.0` -> `motion_sampling_manifest.json`
- **Visual Comparison:** `motion_sampling_visual_comparison.md`
- **Contact Sheets:** `contact_sheets/` (6 category comparison sheets)