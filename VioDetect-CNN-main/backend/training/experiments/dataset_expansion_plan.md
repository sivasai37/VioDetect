# VioDetect-CNN: Dataset Expansion Plan (20 to 50 Videos per Class)

## 1. Executive Summary & Objective

- **Current Dataset Size**: 280 videos (exactly 20 videos $\times$ 14 classes).
- **Target Dataset Size**: ~700 videos (approximately 50 videos $\times$ 14 classes).
- **Goal**: Expand the training dataset by adding **30 new videos per class** (420 additional videos total) while preserving the canonical 14-class alphabetical order and preventing train/validation/test data leakage.
- **Core Strategy**: Leverage the official parent dataset **UCF-Crime**, from which the existing 14 classes were originally created. Because UCF-Crime contains 1,900 videos across the exact same 14 categories, 100% of the expansion can be completed without messy label re-mapping or incompatible video formats.

---

## 2. Publicly Available Datasets Analysis

| Dataset Name | Origin & Citation | Primary Focus | Licensing & Access | Total Size | Compatibility with Existing 14 Classes |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **UCF-Crime** *(Recommended Primary)* | Sultani et al., CVPR 2018 (Univ. of Central Florida) | Real-world CCTV surveillance crimes & anomalies | Free for Academic / Research use (Hugging Face / Kaggle) | ~110 GB full archive (~18 GB for 420 videos) | **14 / 14 classes (100% exact label match)** |
| **RWF-2000** *(Supplementary for Fighting)* | Cheng et al., ICPR 2020 | Real-world 5-second surveillance fights | Free Academic / Research use (GitHub / Kaggle) | ~4.2 GB | **2 / 14 classes** (`Fighting`, `NormalVideos` only) |
| **XD-Violence** *(Supplementary for Blasts/Guns)* | Wu et al., ECCV 2020 | Multi-modal CCTV & dashcam violence | Free Academic / Research use | ~30 GB | **6 / 14 classes** (`Abuse`, `Fighting`, `Shooting`, `Explosion`, `RoadAccidents`, `NormalVideos`) |
| **Hockey Fight / Movie Datasets** | Bermejo et al. / Nievas et al. | Sports & Hollywood movie stunts | Free Open Source | ~1 GB | **Not Recommended**: Sports and staged movies lack realistic CCTV camera angles and lighting. |

---

## 3. Class Coverage Matrix (Existing 14 Classes)

This table shows where additional videos can be sourced for each specific class:

| # | Class Name | Current Videos | Target Videos | Additional Needed | UCF-Crime Available | RWF-2000 Available | XD-Violence Available | Status & Primary Source |
| :-: | :--- | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| 1 | **Abuse** | 20 | 50 | **+30** | ~50 videos | No | Yes | **Sourced from UCF-Crime** |
| 2 | **Arrest** | 20 | 50 | **+30** | ~50 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 3 | **Arson** | 20 | 50 | **+30** | ~50 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 4 | **Assault** | 20 | 50 | **+30** | ~50 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 5 | **Burglary** | 20 | 50 | **+30** | ~100 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 6 | **Explosion** | 20 | 50 | **+30** | ~50 videos | No | Yes | **Sourced from UCF-Crime** *(Optionally XD-Violence)* |
| 7 | **Fighting** | 20 | 50 | **+30** | ~50 videos | 1,000 clips | Yes | **Sourced from UCF-Crime** *(Optionally RWF-2000)* |
| 8 | **NormalVideos** | 20 | 50+ | **+30 to +80** | ~950 videos | 1,000 clips | Yes | **Sourced from UCF-Crime** *(Huge abundance)* |
| 9 | **RoadAccidents** | 20 | 50 | **+30** | ~150 videos | No | Yes | **Sourced from UCF-Crime** |
| 10 | **Robbery** | 20 | 50 | **+30** | ~150 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 11 | **Shooting** | 20 | 50 | **+30** | ~50 videos | No | Yes | **Sourced from UCF-Crime** |
| 12 | **Shoplifting** | 20 | 50 | **+30** | ~50 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 13 | **Stealing** | 20 | 50 | **+30** | ~100 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| 14 | **Vandalism** | 20 | 50 | **+30** | ~50 videos | No | No | **Sourced from UCF-Crime** *(Gap in other datasets)* |
| **Total** | **14 Classes** | **280** | **700** | **+420** | **Plenty Available** | **Fighting/Normal** | **6 Classes** | **All 14 Covered via UCF-Crime** |

### Key Insight:
Specialized crime classes like **Arrest, Arson, Assault, Burglary, Robbery, Shoplifting, Stealing, and Vandalism** do **not** exist in general violence datasets (like RWF-2000 or Hockey Fight). Attempting to mix multiple disparate datasets would introduce severe label ambiguity. **UCF-Crime is the only dataset that naturally and cleanly covers all 14 categories.**

---

## 4. Dataset Licenses, Formats & Download Requirements

### UCF-Crime Details:
- **License**: Academic and Non-Commercial Research Use.
- **Terms**: Open access, free of charge. No individual account approval or API token required for public mirrors.
- **Repository Source**: Hugging Face repository `mteb/ucf-crime` and `jinmang2/ucf_crime`.
- **File Format**: Standalone `.mp4` video files, H.264 video codec, 30 fps, variable surveillance resolutions.
- **Estimated Download Size**:
  - Full dataset (1,900 videos): ~110 GB.
  - **Target subset (420 videos)**: **~16 GB to 20 GB**.
- **Disk Requirement**: Drive `D:` currently has ample capacity for this targeted expansion.

---

## 5. Simplest Practical Approach for a Beginner on Windows

Downloading a 110 GB monolithic ZIP file on Windows often leads to connection timeouts, corrupted extractions, or path-length errors (`MAX_PATH > 260 characters`). 

The simplest, safest, and most reliable workflow is:

### Step 1: Automated File-by-File Download via Python Script
Use the existing download helper pattern ([`focused_v1/download_ucf_crime_subset.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/focused_v1/download_ucf_crime_subset.py)) adapted for the 14 classes:
- It downloads **only individual `.mp4` files directly**, one video at a time.
- If your internet connection drops, running it again simply skips already-downloaded files.
- It places downloaded files into an isolated directory:
  `backend/training/experiments/full14_expanded/raw/<ClassName>/`

### Step 2: Enforce Split Leakage Safety
- The script checks the official UCF-Crime split metadata (`train_001.txt` through `train_004.txt`).
- It ensures new training videos are selected exclusively from the official UCF-Crime **Training** split.
- Official test videos are **never** accidentally downloaded into the training set.

### Step 3: Automated Frame Sampling
Run the existing dataset preparation tool:
```powershell
& "backend/venv/Scripts/python.exe" "backend/training/scripts/prepare_dataset.py" `
    --source "backend/training/experiments/full14_expanded/raw" `
    --destination "backend/training/experiments/full14_expanded/dataset" `
    --frames-per-video 10
```
This splits the videos 70% train / 15% validation / 15% test at the video level and extracts standard 224×224 frames automatically.

---

## 6. What Stays Protected During Expansion

- `backend/model/best_cnn_model.h5` and its backup remain **read-only and untouched**.
- Existing experiments (`full14_v1`, `temporal_gru_v1`, `aggregation_study_v1`) remain completely preserved in their respective folders.
- The production Flask backend, API routes, database, and frontend remain unaffected.
- No new packages or external dependencies are required.

---

## 7. Next Steps (When Approved)

When you are ready to proceed with the expansion:
1. We will create a clean helper script `download_full14_expanded.py` in a new experiment directory `backend/training/experiments/full14_expanded/`.
2. Run a `--dry-run` to preview the exact 420 video filenames and estimated disk usage before downloading a single byte.
3. Download the videos safely and run frame extraction.
