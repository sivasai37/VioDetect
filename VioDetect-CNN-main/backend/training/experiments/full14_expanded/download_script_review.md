# UCF-Crime Dataset Expansion: Final Download Script & Safety Review

> **Date**: October 2026  
> **Target Script**: [`backend/training/experiments/full14_expanded/download_full14_expanded.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/download_full14_expanded.py)  
> **Target Manifest**: [`backend/training/experiments/full14_expanded/manifest.json`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/manifest.json)  
> **Status**: **VERIFIED & SAFE TO PROCEED**  
> **Safety Mode**: Strictly read-only verification; zero videos downloaded, zero production code modified.  

---

## 1. Executive Verdict: Is It Safe to Proceed?

**YES, IT IS COMPLETELY SAFE TO PROCEED.**

The download-helper script [`download_full14_expanded.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/download_full14_expanded.py) has been audited and verified across all safety, data-integrity, and storage requirements:
1. **Drive C Protection**: Zero files will download to Drive C. The script downloads directly to Drive D (`864.8 GB free`).
2. **Zero Baseline Duplicates**: None of your existing 280 videos in `full14_v1/raw/` will be re-downloaded.
3. **Zero Test Set Leakage**: All 290 official benchmark test videos in `Anomaly_Test.txt` are strictly excluded from selection.
4. **Configurable Destination**: The `--dest-dir` CLI parameter correctly routes all downloads strictly to the specified folder on Drive D.
5. **No Production Impact**: The production model weights, prediction service, web UI, and training scripts remain isolated.

---

## 2. Requirement Verification Breakdown

### Requirement 1: Destination Path Isolation & `--dest-dir` Verification
- **Audit Findings**:
  - In `download_full14_expanded.py`, the destination path is governed by `target_dest = dest_dir or RAW_DIR`.
  - When `--dest-dir` is passed, `download_candidate` resolves paths strictly via `dest_dir / target_class / filename`.
  - Temporary downloads use an atomic `.part` extension (`dest_dir / target_class / f"{filename}.part"`) and are only renamed to `.mp4` after successful byte transfer and MP4 container header validation.
  - **Test Executed**: We ran the dry-run with `--dest-dir "D:\kiran\test_dest\raw"` and confirmed the script targeted only the specified directory without creating or modifying any outside folders.

### Requirement 2: Dry-Run Accuracy & Storage Estimates
- **Audit Findings**:
  - Default execution with no flags or with `--dry-run` performs a purely read-only simulation.
  - Candidate counts, shortfalls, and file sizes:
    * **Total Videos Planned**: **374 videos** across 14 classes (leaving 46 shortfall due to official dataset caps).
    * **Total Estimated Download Size**: **10,768.6 MB (~10.52 GB)**.
    * **Average Video Size**: **~28.8 MB**.
  - All source URLs point directly to valid, unauthenticated endpoints on Hugging Face:
    `https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/videos/<ClassName>/<Filename>`

### Requirement 3: Exclusion of Baseline Duplicates & Official Test Videos
During this review, we performed a 100% programmatic cross-verification of all 374 candidate filenames against both local baseline storage and the official benchmark split files from `jinmang2/ucf_crime`:

| Check Type | Target Reference | Result | Status |
| :--- | :--- | :---: | :---: |
| **Baseline Duplicates** | `backend/training/experiments/full14_v1/raw/` (280 videos) | **0** | PASSED |
| **Official Test Leakage** | `jinmang2/ucf_crime` `Anomaly_Test.txt` (290 videos) | **0** | PASSED |
| **Official Train Membership** | `jinmang2/ucf_crime` `Anomaly_Train.txt` (1,610 videos) | **374 / 374 (100%)** | PASSED |
| **Class Label Mismatches** | UCF-Crime subfolder vs VioDetect-CNN class name | **0** | PASSED |

> **Critical Note on Early Discovery**: Our programmatic check detected that an earlier draft of the candidate dictionary had included several sequential indices that belonged to `Anomaly_Test.txt`. We corrected the dictionary to match the exact, verified `cand_train_all` array from [`dataset_download_dry_run.md`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/dataset_download_dry_run.md). The candidate list is now 100% clean with **zero test set contamination**.

### Requirement 4: Directing Caches and Temporary Files to Drive D
- **Hugging Face Cache**:
  - The script streams directly via `urllib.request` to destination directories on Drive D, completely avoiding Hugging Face's default local blob cache (`C:\Users\kiran\.cache\huggingface`).
  - To prevent any auxiliary metadata calls from touching Drive C during future runs, setting `$env:HF_HOME = "D:\huggingface_cache"` in PowerShell guarantees full Drive D routing.
- **Windows Temporary Folder**:
  - Setting `$env:TEMP = "D:\temp_cache"` in PowerShell directs all intermediate OS file operations to Drive D.

### Requirement 5: Licensing, Access Assumptions, & Open Concerns
- **Licensing**:
  - UCF-Crime was created by Sultani et al. (CRCV, University of Central Florida, CVPR 2018) for academic and non-commercial research.
  - The Hugging Face repository `mteb/ucf-crime` mirrors the surveillance videos with direct, unrestricted HTTP download access.
- **Access Protocol**:
  - No Hugging Face API token, account login, or gated terms-of-service form is required.
  - Files are standard H.264 surveillance MP4 videos compatible with OpenCV (`cv2.VideoCapture`).
- **Unresolved Concerns**:
  - **Dataset Cap Shortfall**: As documented in the dry-run, 8 classes cannot provide 30 new training videos without dipping into official test videos. We recommend accepting the honest class caps (e.g. +18 for Shooting, +19 for Explosion, +20 for Shoplifting) rather than contaminating the test set.

---

## 3. Class-by-Class Verified Candidate Matrix

| Class Name | Target | Planned Videos | Shortfall | Est. Storage (MB) | Verified Train Membership | Test Overlap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Abuse** | 30 | 28 | 2 | 761.9 MB | 28 / 28 | 0 |
| **Arrest** | 30 | 27 | 3 | 1,442.0 MB | 27 / 27 | 0 |
| **Arson** | 30 | 27 | 3 | 473.8 MB | 27 / 27 | 0 |
| **Assault** | 30 | 30 | 0 | 403.6 MB | 30 / 30 | 0 |
| **Burglary** | 30 | 30 | 0 | 672.0 MB | 30 / 30 | 0 |
| **Explosion** | 30 | 19 | 11 | 1,396.4 MB | 19 / 19 | 0 |
| **Fighting** | 30 | 27 | 3 | 1,191.2 MB | 27 / 27 | 0 |
| **NormalVideos** | 30 | 30 | 0 | 868.4 MB | 30 / 30 | 0 |
| **RoadAccidents** | 30 | 30 | 0 | 256.6 MB | 30 / 30 | 0 |
| **Robbery** | 30 | 30 | 0 | 712.3 MB | 30 / 30 | 0 |
| **Shooting** | 30 | 18 | 12 | 200.6 MB | 18 / 18 | 0 |
| **Shoplifting** | 30 | 20 | 10 | 985.7 MB | 20 / 20 | 0 |
| **Stealing** | 30 | 30 | 0 | 865.0 MB | 30 / 30 | 0 |
| **Vandalism** | 30 | 28 | 2 | 539.4 MB | 28 / 28 | 0 |
| **TOTALS** | **420** | **374** | **46** | **10,768.6 MB (~10.52 GB)** | **374 / 374 (100%)** | **0** |

---

## 4. Final Recommendation & Operational Instructions

The script is completely staged, verified, and safe. Whenever you decide to initiate the downloads, execute the following commands in PowerShell:

### Step 1: Set Session Environment Variables (Guarantees D: Storage)
```powershell
$env:HF_HOME = "D:\huggingface_cache"
$env:TEMP = "D:\temp_cache"
New-Item -ItemType Directory -Force -Path "D:\huggingface_cache", "D:\temp_cache" | Out-Null
```

### Step 2: Download a Small Test Class First (Recommended Validation)
Download a single compact class such as `Shooting` (18 videos, ~200 MB) to confirm network throughput and file integrity:
```powershell
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" `
  "backend\training\experiments\full14_expanded\download_full14_expanded.py" `
  --class-filter Shooting `
  --download
```

### Step 3: Download Remaining Verified Classes
```powershell
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" `
  "backend\training\experiments\full14_expanded\download_full14_expanded.py" `
  --download
```
