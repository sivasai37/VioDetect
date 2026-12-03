# VioDetect-CNN: Expanded Dataset V2 Preparation Report

> **Date**: 2026-11-01 23:32:33  
> **Pipeline Execution Time**: 180.74s (3.01 mins)  
> **Dataset Root**: `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\dataset_v2`  
> **Split Partition Strategy**: Authoritative Baseline Preservation + Training-Only UCF-Crime Expansion  
> **Integrity Status**: **100% VERIFIED PASS (0 Data Leakage)**  

---

## 1. Executive Summary

The corrected dataset preparation pipeline (`prepare_combined_dataset_v2.py`) has successfully produced an isolated, leakage-free 654-video dataset.

### Key Achievements:
1. **Authoritative Baseline Split Preservation**: All 280 baseline videos retain their exact historical partitions (195 Train / 42 Validation / 43 Test) as dictated by `temporal_gru_v1/manifest.json`.
2. **Benchmark Integrity Guaranteed**: Zero baseline test or validation videos were reassigned to training.
3. **100% Training Expansion Compliance**: All 374 newly downloaded videos from UCF-Crime `Anomaly_Train` were assigned exclusively to `train/`.
4. **Exact Target Counts Achieved**: Exactly 569 Training, 42 Validation, and 43 Testing videos (6,540 total frames).
5. **Strict Frame Validation**: 100% of the 6,540 extracted JPEG frames are verified at 224x224 RGB, with 0 corrupted or zero-byte files.

---

## 2. Overall Dataset Partition Summary

| Split Partition | Baseline Videos | Expanded Videos | Total Videos | Frames Extracted | Percentage of Total | Role in Pipeline |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Training (`train/`)** | 195 | 374 | **569** | **5,690** | 87.0% | Model parameter optimization & feature representation learning |
| **Validation (`validation/`)** | 42 | 0 | **42** | **420** | 6.4% | Hyperparameter tuning, early stopping, and validation loss tracking |
| **Testing (`test/`)** | 43 | 0 | **43** | **430** | 6.6% | Fixed unbiased benchmark evaluation (comparable with baseline) |
| **Grand Total** | **280** | **374** | **654** | **6,540** | **100.0%** | Full 14-class surveillance violence detection corpus |

---

## 3. Class-by-Class Video and Frame Distribution

| Class Name | Train Videos (Frames) | Val Videos (Frames) | Test Videos (Frames) | Total Videos | Total Frames |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Abuse** | 42 (420) | 3 (30) | 3 (30) | **48** | **480** |
| **Arrest** | 41 (410) | 3 (30) | 3 (30) | **47** | **470** |
| **Arson** | 41 (410) | 3 (30) | 3 (30) | **47** | **470** |
| **Assault** | 44 (440) | 3 (30) | 3 (30) | **50** | **500** |
| **Burglary** | 44 (440) | 3 (30) | 3 (30) | **50** | **500** |
| **Explosion** | 33 (330) | 3 (30) | 3 (30) | **39** | **390** |
| **Fighting** | 41 (410) | 3 (30) | 3 (30) | **47** | **470** |
| **NormalVideos** | 43 (430) | 3 (30) | 4 (40) | **50** | **500** |
| **RoadAccidents** | 44 (440) | 3 (30) | 3 (30) | **50** | **500** |
| **Robbery** | 44 (440) | 3 (30) | 3 (30) | **50** | **500** |
| **Shooting** | 32 (320) | 3 (30) | 3 (30) | **38** | **380** |
| **Shoplifting** | 34 (340) | 3 (30) | 3 (30) | **40** | **400** |
| **Stealing** | 44 (440) | 3 (30) | 3 (30) | **50** | **500** |
| **Vandalism** | 42 (420) | 3 (30) | 3 (30) | **48** | **480** |
| **TOTAL** | **569 (5690)** | **42 (420)** | **43 (430)** | **654** | **6,540** |

---

## 4. Verification Check Results

| Verification Test | Expected Standard | Actual Observed Result | Compliance Status |
| :--- | :--- | :--- | :---: |
| **Baseline Retention** | 100% of 280 baseline videos in original split | 280 / 280 matched authoritative manifest | **PASS** |
| **Expansion Routing** | 100% of 374 expanded videos in training split | 374 / 374 assigned exclusively to train | **PASS** |
| **Stem Cross-Leakage** | 0 video stems overlapping between splits | 0 Train-Val, 0 Train-Test, 0 Val-Test | **PASS** |
| **Extracted Frame Count** | Exactly 6,540 frames (10 per video) | 6,540 valid JPEG files on disk | **PASS** |
| **Frame Dimensions** | Exactly 224 x 224 pixels | 6,540 / 6,540 verified 224x224 | **PASS** |
| **Color Channels** | Standard 3-channel RGB | 6,540 / 6,540 verified 3-channel | **PASS** |
| **Frame Integrity** | 0 corrupted or 0-byte images | 0 corrupted / 0 empty frames | **PASS** |
| **Source File Preservation** | Baseline and expanded raw files untouched | All mtimes unchanged; 0 raw files altered | **PASS** |
