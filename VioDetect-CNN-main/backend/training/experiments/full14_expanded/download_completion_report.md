# VioDetect-CNN Dataset Expansion: Final Download Completion Report

> **Experiment**: `full14_expanded`  
> **Source Repository**: `mteb/ucf-crime` (Hugging Face)  
> **Target Folder**: `backend/training/experiments/full14_expanded/raw/` (Drive D)  
> **Manifest**: `backend/training/experiments/full14_expanded/manifest.json`  
> **Date**: November 1, 2026  
> **Status**: **100% COMPLETED (374 / 374 Videos)**

---

## 1. Executive Summary

The full dataset expansion for all 14 classes in the VioDetect-CNN project has successfully completed. All planned candidate videos were downloaded directly to Drive D with zero leakage into official benchmark test partitions, zero baseline duplicate collisions, and zero modification of production code or models.

### Key Metrics

| Metric | Target | Result | Status |
| :--- | :---: | :---: | :---: |
| **Total Candidates Planned** | 374 | **374 videos** | **100%** |
| **Successful Downloads** | 374 | **374 videos** | **100% Pass** |
| **Failed Downloads** | 0 | **0 videos** | **0 Failures** |
| **Total Download Storage** | ~10.5 GB | **11,291,652,785 bytes (10.52 GB)** | **Exact Match** |
| **Shooting Class Preservation** | 18 skipped | **18 skipped in 0.05s & preserved** | **Pass** |
| **Baseline Dataset (280 vids)** | Untouched | **280 / 280 intact across 14 classes** | **100% Protected** |
| **Manifest Audit Trail** | 374 entries | **374 entries with SHA-256 hashes** | **Complete** |

---

## 2. Class-by-Class Final Download Breakdown

| # | Class Name | Video Count | Downloaded Size (MB) | Integrity Check | Manifest Status |
| :-: | :--- | :---: | :---: | :---: | :---: |
| 1 | `Abuse` | 28 | 761.85 MB | Verified H.264 MP4 | `completed` |
| 2 | `Arrest` | 27 | 1,441.98 MB | Verified H.264 (26 MP4 + 1 AVI) | `completed` |
| 3 | `Arson` | 27 | 473.80 MB | Verified H.264 MP4 | `completed` |
| 4 | `Assault` | 30 | 403.59 MB | Verified H.264 MP4 | `completed` |
| 5 | `Burglary` | 30 | 671.97 MB | Verified H.264 MP4 | `completed` |
| 6 | `Explosion` | 19 | 1,396.40 MB | Verified H.264 MP4 | `completed` |
| 7 | `Fighting` | 27 | 1,191.18 MB | Verified H.264 MP4 | `completed` |
| 8 | `NormalVideos` | 30 | 868.36 MB | Verified H.264 MP4 | `completed` |
| 9 | `RoadAccidents` | 30 | 256.55 MB | Verified H.264 MP4 | `completed` |
| 10 | `Robbery` | 30 | 712.25 MB | Verified H.264 MP4 | `completed` |
| 11 | `Shooting` | 18 | 200.58 MB | Verified H.264 MP4 | `completed` |
| 12 | `Shoplifting` | 20 | 985.68 MB | Verified H.264 MP4 | `completed` |
| 13 | `Stealing` | 30 | 864.98 MB | Verified H.264 MP4 | `completed` |
| 14 | `Vandalism` | 28 | 539.40 MB | Verified H.264 MP4 | `completed` |
| **Total** | **14 Classes** | **374** | **10,768.56 MB (10.52 GB)** | **100% Valid Video Streams** | **374 / 374** |

---

## 3. Data Integrity & Safety Guarantees Confirmed

1. **Drive D Exclusivity**: All 10.52 GB of raw video reside exclusively on Drive D (`D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\raw\`). Zero gigabytes touched the constrained C: system drive.
2. **Benchmark Integrity**: No video from the official UCF-Crime test set (`Anomaly_Test.txt`) was downloaded.
3. **Baseline Isolation**: The original 280-video training dataset in `backend/training/experiments/full14_v1/raw/` remains 100% untouched with exactly 20 videos per class.
4. **Audit Trail**: Every video has its URL, size in bytes, destination path, and computed SHA-256 checksum saved in `backend/training/experiments/full14_expanded/manifest.json`.
5. **No Production Impact**: Production weights (`best_cnn_model.h5`), inference services, and UI code were completely unmodified.

