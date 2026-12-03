# VioDetect-CNN Dataset Expansion: Dataset Preparation & Sampling Report

> **Experiment**: `full14_expanded`  
> **Target Dataset Root**: `backend/training/experiments/full14_expanded/dataset/` (Drive D)  
> **Dataset Manifest**: `backend/training/experiments/full14_expanded/dataset_manifest.json`  
> **Preparation Date**: November 1, 2026  
> **Pipeline Script**: [`prepare_combined_dataset.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/prepare_combined_dataset.py)  
> **Status**: **100% PREPARED, VERIFIED, & READY FOR TRAINING**

---

## 1. Executive Summary (In Plain English)

The expanded dataset for your 14-class violence detection AI is now **fully prepared, uniformly sampled, and split into training, validation, and test folders**.

### What Was Done?
1. **Combined Two Video Libraries Safely**: We took your **280 original videos** (`full14_v1/raw`) and joined them with your **374 newly verified videos** (`full14_expanded/raw`) to create a grand total of **654 surveillance videos**.
2. **Uniform Frame Extraction**: For every single video, the preparation script opened the video file, calculated 10 evenly spaced moments throughout its playback, and saved each moment as a high-quality **224 × 224 pixel JPEG image**.
3. **Smart Video-Level Splitting (Zero Cheating / No Data Leakage)**: We split the dataset by **entire video clips**, not by individual pictures. That means if a video was chosen for the Test set, **all 10 of its frames are strictly locked into the Test folder**. The AI will never be trained on images from a video it is tested on.
4. **Reproducible & Deterministic**: We used a fixed random seed (`seed = 42`). Anyone running the script will get the exact same video-to-split assignments every single time.
5. **Completely Isolated on Drive D**: The prepared dataset occupies only **115.78 MB** directly on Drive D, leaving your original raw videos, production models, and Drive C completely untouched.

---

## 2. Dataset Pipeline Specifications

| Parameter | Configuration Setting | Purpose / Impact |
| :--- | :---: | :--- |
| **Baseline Source** | `backend/training/experiments/full14_v1/raw/` | Original 280 videos (20/class) |
| **Expanded Source** | `backend/training/experiments/full14_expanded/raw/` | 374 newly verified videos |
| **Output Destination** | `backend/training/experiments/full14_expanded/dataset/` | Isolated from baseline `backend/training/dataset/` |
| **Total Videos Processed** | **654 videos** (280 baseline + 374 expanded) | 2.3× larger than original corpus (+133%) |
| **Frames Extracted Per Video** | **10 frames** | Uniform temporal spacing across duration |
| **Frame Dimensions** | **224 × 224 pixels** (RGB, 3-channel) | Native input size for MobileNetV2 / ResNet50 |
| **Total Frames Generated** | **6,540 JPEG images** | Exactly 654 videos × 10 frames/video |
| **Split Ratios** | **70% Train / 15% Val / 15% Test** | Standard machine learning partition |
| **Random Seed** | `42` | Guarantees 100% deterministic reproducibility |
| **Extraction Runtime** | **399.87 seconds (~6.66 minutes)** | High-throughput sequential processing |
| **Disk Space Consumed** | **115.78 MB** (121,406,851 bytes) | Extremely compact footprint on Drive D |

---

## 3. Complete Class Breakdown by Split

Every class was partitioned strictly at the video level. The table below presents the exact video count and frame count for every class across all three splits:

| Class Name | Baseline | Expanded | Total Videos | Total Frames | Train (70%) | Validation (15%) | Test (15%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Abuse** | 20 | 28 | **48** | **480** | 33 vids (330 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Arrest** | 20 | 27 | **47** | **470** | 32 vids (320 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Arson** | 20 | 27 | **47** | **470** | 32 vids (320 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Assault** | 20 | 30 | **50** | **500** | 35 vids (350 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Burglary** | 20 | 30 | **50** | **500** | 35 vids (350 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Explosion** | 20 | 19 | **39** | **390** | 27 vids (270 frames) | 5 vids (50 frames) | 7 vids (70 frames) |
| **Fighting** | 20 | 27 | **47** | **470** | 32 vids (320 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **NormalVideos** | 20 | 30 | **50** | **500** | 35 vids (350 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **RoadAccidents** | 20 | 30 | **50** | **500** | 35 vids (350 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Robbery** | 20 | 30 | **50** | **500** | 35 vids (350 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Shooting** | 20 | 18 | **38** | **380** | 26 vids (260 frames) | 5 vids (50 frames) | 7 vids (70 frames) |
| **Shoplifting** | 20 | 20 | **40** | **400** | 28 vids (280 frames) | 6 vids (60 frames) | 6 vids (60 frames) |
| **Stealing** | 20 | 30 | **50** | **500** | 35 vids (350 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **Vandalism** | 20 | 28 | **48** | **480** | 33 vids (330 frames) | 7 vids (70 frames) | 8 vids (80 frames) |
| **TOTALS** | **280** | **374** | **654** | **6,540** | **453 vids (4,530 frames)** | **93 vids (930 frames)** | **108 vids (1,080 frames)** |

### Split Proportions Summary:
- **Training Split**: **453 videos (4,530 frames)** $\rightarrow$ **69.27%** of the dataset
- **Validation Split**: **93 videos (930 frames)** $\rightarrow$ **14.22%** of the dataset
- **Testing Split**: **108 videos (1,080 frames)** $\rightarrow$ **16.51%** of the dataset

---

## 4. Data Leakage & Split Isolation Audit

A common flaw in machine learning video pipelines is "frame leakage": when frame 1 of a video ends up in the training set, while frame 2 of that same video ends up in the test set. Because frame 1 and frame 2 look almost identical, the model gets artificially high test scores without actually learning general violence patterns.

To prove zero data leakage occurred:
1. **Stem-Level Video Matching**: We recorded the base filename of every video in Train, Validation, and Test:
   - **Train $\cap$ Validation Overlap**: **0 videos**
   - **Train $\cap$ Test Overlap**: **0 videos**
   - **Validation $\cap$ Test Overlap**: **0 videos**
2. **Deterministic Splitting**: Video lists were sorted alphabetically before shuffling with `random.seed(42)`.
3. **Held-Out Test Set**: The 108 test videos (1,080 frames) will serve as an uncompromised evaluation benchmark.

---

## 5. Post-Preparation File & Integrity Audit

| Verification Check | Target / Expectation | Measured Result | Status |
| :--- | :---: | :---: | :---: |
| **Total Frames Generated** | Exactly 6,540 | **6,540 JPEG files** |  **Pass** |
| **Corrupted / 0-Byte Frames** | 0 | **0 frames** |  **Pass** |
| **Image Dimensions** | 224 × 224 pixels | **224 × 224 on all 6,540 files** |  **Pass** |
| **Color Channels** | 3 channels (RGB) | **3 channels on all 6,540 files** |  **Pass** |
| **Extraction Failures** | 0 videos failed | **0 videos failed (654/654 success)** |  **Pass** |
| **`Arrest050` AVI File Processing** | Successfully sampled | **All 10 frames extracted cleanly** |  **Pass** |

---

## 6. Safety & Immutability Guarantees Confirmed

- **Original Baseline Untouched**: All 280 videos in `backend/training/experiments/full14_v1/raw/` retain their exact original file sizes and September 2026 timestamps.
- **Expanded Raw Videos Untouched**: All 374 downloaded videos in `backend/training/experiments/full14_expanded/raw/` were read without modification or deletion.
- **Production Model Safe**: `backend/model/best_cnn_model.h5` remains 100% read-only and unmodified.
- **No Dependencies Installed**: Used existing environment packages only.
- **Strictly on Drive D**: All 115.78 MB of new frames reside entirely within `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\dataset\`.

---

## 7. Directory Structure Created on Disk

```text
backend/training/experiments/full14_expanded/
├── dataset_manifest.json               # Full JSON tracking all 654 videos & 6,540 frame files
├── dataset_preparation_report.md        # This preparation and verification report
├── prepare_combined_dataset.py         # Dedicated, reproducible extraction script
├── raw/                                # 374 downloaded videos (10.52 GB on Drive D)
└── dataset/                            # 6,540 extracted JPEG frames (115.78 MB on Drive D)
    ├── train/                          # 453 videos / 4,530 frames (70%)
    │   ├── Abuse/                      # 330 frames (33 videos)
    │   ├── Arrest/                     # 320 frames (32 videos)
    │   ├── Arson/                      # 320 frames (32 videos)
    │   ├── Assault/                    # 350 frames (35 videos)
    │   ├── Burglary/                   # 350 frames (35 videos)
    │   ├── Explosion/                  # 270 frames (27 videos)
    │   ├── Fighting/                   # 320 frames (32 videos)
    │   ├── NormalVideos/               # 350 frames (35 videos)
    │   ├── RoadAccidents/              # 350 frames (35 videos)
    │   ├── Robbery/                    # 350 frames (35 videos)
    │   ├── Shooting/                   # 260 frames (26 videos)
    │   ├── Shoplifting/                # 280 frames (28 videos)
    │   ├── Stealing/                   # 350 frames (35 videos)
    │   └── Vandalism/                  # 330 frames (33 videos)
    ├── validation/                     # 93 videos / 930 frames (15%)
    │   └── [14 class subfolders...]    # 50 to 70 frames per class
    └── test/                           # 108 videos / 1,080 frames (15%)
        └── [14 class subfolders...]    # 60 to 80 frames per class
```

---

## 8. Next Step: Model Training (When You Decide to Train)

Your dataset is ready for training. When you choose to train a candidate model, the safe command to fine-tune without overwriting production files is:

```powershell
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" `
  "backend\training\scripts\train_finetune.py" `
  --dataset "backend\training\experiments\full14_expanded\dataset" `
  --model-out "backend\training\experiments\full14_expanded\results\candidate_full14_expanded.h5" `
  --stage1-epochs 10 `
  --stage2-epochs 15 `
  --batch-size 16
```

