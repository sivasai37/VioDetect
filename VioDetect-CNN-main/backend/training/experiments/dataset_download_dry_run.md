# UCF-Crime Dataset Expansion: Safe Read-Only Dry-Run Plan

> **Status**: Verified Dry-Run Report  
> **Date**: October 2026  
> **Scope**: Target expansion of 30 additional videos per class across 14 classes (from 20 to ~50 videos)  
> **Safety**: Strictly read-only; zero videos downloaded, zero dependencies installed, zero production or dataset files modified.

---

## 1. Executive Summary

This dry-run audits the feasibility of safely adding 30 videos per class from UCF-Crime to the VioDetect-CNN project.

### Key Findings
1. **Download Source Verified**: The Hugging Face dataset repository `mteb/ucf-crime` hosts all **1,900 individual `.mp4` video files** directly accessible over standard HTTPS/API without downloading massive uncompressed archives.
2. **Duplicate Inventory**: All **280 existing local source videos** in `backend/training/experiments/full14_v1/raw` (20 per class) were matched 1-to-1 against `mteb/ucf-crime`. Exactly 280 duplicates were identified and excluded from the candidate pool.
3. **Official Train/Test Split Realities & Shortfall**: UCF-Crime has 50 videos total for 8 anomaly classes. Under the official benchmark Anomaly Detection split (`Anomaly_Train.txt` vs `Anomaly_Test.txt`), official test videos must never be used for training. Consequently:
   - **6 classes meet or exceed the 30-video target**: Assault (30), Burglary (70), NormalVideos (780), RoadAccidents (118), Robbery (125), and Stealing (76).
   - **8 classes have a verifiable training shortfall**: Abuse (28 available, shortfall: 2), Arrest (27 available, shortfall: 3), Arson (27 available, shortfall: 3), Explosion (19 available, shortfall: 11), Fighting (27 available, shortfall: 3), Shooting (18 available, shortfall: 12), Shoplifting (20 available, shortfall: 10), and Vandalism (28 available, shortfall: 2).
   - **No entries have been invented**: As required by project guidelines, exact shortfalls are reported rather than placeholder videos.
4. **Split Paradigm Contrast**: Under Action Recognition Split 1 (`train_001.txt`), exactly 30 training candidates are available for each class, but using this split would cause test set misalignment against the standard Anomaly benchmark.

---

## 2. Dataset Access, Licensing, and Verification

### Source Details
- **Dataset**: UCF-Crime (Real-World Anomaly Detection in Surveillance Videos, Sultani et al., CVPR 2018).
- **Official Authors/Institution**: Center for Research in Computer Vision (CRCV), University of Central Florida.
- **Mirror Repository**: Hugging Face `mteb/ucf-crime`.
- **Split Manifest Repository**: Hugging Face `jinmang2/ucf_crime`.
- **Format**: Individual H.264/MP4 video files at original surveillance resolution.
- **Class Folders**: Videos are partitioned into folders named identically to the 14 project classes (`Abuse`, `Arrest`, `Arson`, `Assault`, `Burglary`, `Explosion`, `Fighting`, `RoadAccidents`, `Robbery`, `Shooting`, `Shoplifting`, `Stealing`, `Vandalism`, and `Training_Normal`/`Testing_Normal`).

### Terms of Use & Licensing Considerations
- **Research Non-Commercial Use**: UCF-Crime was gathered from public surveillance clips for academic and non-commercial research.
- **Direct Granular Access**: Access via `huggingface_hub` (`hf_hub_download` or direct URLs) allows downloading exactly the required files one-by-one. No monolithic 40GB+ archive download is needed on Windows.
- **No Authentication Gate**: Both `mteb/ucf-crime` and `jinmang2/ucf_crime` are publicly readable without API keys or gated user agreements.

---

## 3. Duplicate and Split Audit Matrix

| Class | Local Existing | UCF-Crime Total | Duplicates | Available Candidates | Benchmark Train Avail | Benchmark Test (Protected) | 30-Video Target Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Abuse | 20 | 50 | 20 | 30 | 28 | 2 | **SHORTFALL: 2** (Only 28 train avail) |
| Arrest | 20 | 50 | 20 | 30 | 27 | 3 | **SHORTFALL: 3** (Only 27 train avail) |
| Arson | 20 | 50 | 20 | 30 | 27 | 3 | **SHORTFALL: 3** (Only 27 train avail) |
| Assault | 20 | 50 | 20 | 30 | 30 | 0 | **Complete** (Exact 30) |
| Burglary | 20 | 100 | 20 | 80 | 70 | 10 | **Complete** (Surplus: +40) |
| Explosion | 20 | 50 | 20 | 30 | 19 | 11 | **SHORTFALL: 11** (Only 19 train avail) |
| Fighting | 20 | 50 | 20 | 30 | 27 | 3 | **SHORTFALL: 3** (Only 27 train avail) |
| NormalVideos | 20 | 950 | 20 | 930 | 780 | 150 | **Complete** (Surplus: +750) |
| RoadAccidents | 20 | 150 | 20 | 130 | 118 | 12 | **Complete** (Surplus: +88) |
| Robbery | 20 | 150 | 20 | 130 | 125 | 5 | **Complete** (Surplus: +95) |
| Shooting | 20 | 50 | 20 | 30 | 18 | 12 | **SHORTFALL: 12** (Only 18 train avail) |
| Shoplifting | 20 | 50 | 20 | 30 | 20 | 10 | **SHORTFALL: 10** (Only 20 train avail) |
| Stealing | 20 | 100 | 20 | 80 | 76 | 4 | **Complete** (Surplus: +46) |
| Vandalism | 20 | 50 | 20 | 30 | 28 | 2 | **SHORTFALL: 2** (Only 28 train avail) |

---

## 4. Why the Shortfall Occurs (and Why Test Videos Must Stay Protected)

In UCF-Crime, 8 categories contain only **50 videos in total** across the entire dataset:
- `Abuse` (50 videos)
- `Arrest` (50 videos)
- `Arson` (50 videos)
- `Explosion` (50 videos)
- `Fighting` (50 videos)
- `Shooting` (50 videos)
- `Shoplifting` (50 videos)
- `Vandalism` (50 videos)

Because 20 videos are already used in the project, exactly 30 videos remain in UCF-Crime for each of these classes. However, the official UCF-Crime benchmark reserves between 2 and 12 of these remaining videos for the official test set (`Anomaly_Test.txt`):
- For `Explosion`, 11 of the remaining 30 videos belong to the official test set, leaving only 19 valid training videos.
- For `Shooting`, 12 of the remaining 30 videos belong to the official test set, leaving only 18 valid training videos.
- For `Shoplifting`, 10 of the remaining 30 videos belong to the official test set, leaving only 20 valid training videos.

Selecting those test videos for training would contaminate the benchmark evaluation and cause data leakage. Therefore, the honest training yield from UCF-Crime alone is capped at the counts shown above.

---

## 5. Proposed Candidate Video Preview Listing

The table below lists up to 30 verified candidate training videos per class. Source paths refer to repository `mteb/ucf-crime`.

### Class: `Abuse`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 28
- **Target Selection (Max 30)**: 28 videos
- **SHORTFALL**: 2 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 2 (e.g., `Abuse028_x264.mp4, Abuse030_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Abuse021_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse021_x264.mp4` |
| 2 | `Abuse022_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse022_x264.mp4` |
| 3 | `Abuse023_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse023_x264.mp4` |
| 4 | `Abuse024_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse024_x264.mp4` |
| 5 | `Abuse025_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse025_x264.mp4` |
| 6 | `Abuse026_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse026_x264.mp4` |
| 7 | `Abuse027_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse027_x264.mp4` |
| 8 | `Abuse029_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse029_x264.mp4` |
| 9 | `Abuse031_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse031_x264.mp4` |
| 10 | `Abuse032_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse032_x264.mp4` |
| 11 | `Abuse033_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse033_x264.mp4` |
| 12 | `Abuse034_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse034_x264.mp4` |
| 13 | `Abuse035_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse035_x264.mp4` |
| 14 | `Abuse036_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse036_x264.mp4` |
| 15 | `Abuse037_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse037_x264.mp4` |
| 16 | `Abuse038_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse038_x264.mp4` |
| 17 | `Abuse039_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse039_x264.mp4` |
| 18 | `Abuse040_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse040_x264.mp4` |
| 19 | `Abuse041_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse041_x264.mp4` |
| 20 | `Abuse042_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse042_x264.mp4` |
| 21 | `Abuse043_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse043_x264.mp4` |
| 22 | `Abuse044_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse044_x264.mp4` |
| 23 | `Abuse045_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse045_x264.mp4` |
| 24 | `Abuse046_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse046_x264.mp4` |
| 25 | `Abuse047_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse047_x264.mp4` |
| 26 | `Abuse048_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse048_x264.mp4` |
| 27 | `Abuse049_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse049_x264.mp4` |
| 28 | `Abuse050_x264.mp4` | `Anomaly_Train` | `videos/Abuse/Abuse050_x264.mp4` |

### Class: `Arrest`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 27
- **Target Selection (Max 30)**: 27 videos
- **SHORTFALL**: 3 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 3 (e.g., `Arrest024_x264.mp4, Arrest030_x264.mp4, Arrest039_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Arrest021_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest021_x264.mp4` |
| 2 | `Arrest022_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest022_x264.mp4` |
| 3 | `Arrest023_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest023_x264.mp4` |
| 4 | `Arrest025_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest025_x264.mp4` |
| 5 | `Arrest026_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest026_x264.mp4` |
| 6 | `Arrest027_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest027_x264.mp4` |
| 7 | `Arrest028_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest028_x264.mp4` |
| 8 | `Arrest029_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest029_x264.mp4` |
| 9 | `Arrest031_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest031_x264.mp4` |
| 10 | `Arrest032_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest032_x264.mp4` |
| 11 | `Arrest033_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest033_x264.mp4` |
| 12 | `Arrest034_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest034_x264.mp4` |
| 13 | `Arrest035_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest035_x264.mp4` |
| 14 | `Arrest036_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest036_x264.mp4` |
| 15 | `Arrest037_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest037_x264.mp4` |
| 16 | `Arrest038_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest038_x264.mp4` |
| 17 | `Arrest040_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest040_x264.mp4` |
| 18 | `Arrest041_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest041_x264.mp4` |
| 19 | `Arrest042_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest042_x264.mp4` |
| 20 | `Arrest043_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest043_x264.mp4` |
| 21 | `Arrest044_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest044_x264.mp4` |
| 22 | `Arrest046_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest046_x264.mp4` |
| 23 | `Arrest047_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest047_x264.mp4` |
| 24 | `Arrest048_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest048_x264.mp4` |
| 25 | `Arrest049_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest049_x264.mp4` |
| 26 | `Arrest050_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest050_x264.mp4` |
| 27 | `Arrest051_x264.mp4` | `Anomaly_Train` | `videos/Arrest/Arrest051_x264.mp4` |

### Class: `Arson`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 27
- **Target Selection (Max 30)**: 27 videos
- **SHORTFALL**: 3 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 3 (e.g., `Arson022_x264.mp4, Arson035_x264.mp4, Arson041_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Arson023_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson023_x264.mp4` |
| 2 | `Arson024_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson024_x264.mp4` |
| 3 | `Arson025_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson025_x264.mp4` |
| 4 | `Arson026_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson026_x264.mp4` |
| 5 | `Arson027_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson027_x264.mp4` |
| 6 | `Arson028_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson028_x264.mp4` |
| 7 | `Arson029_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson029_x264.mp4` |
| 8 | `Arson030_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson030_x264.mp4` |
| 9 | `Arson031_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson031_x264.mp4` |
| 10 | `Arson032_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson032_x264.mp4` |
| 11 | `Arson034_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson034_x264.mp4` |
| 12 | `Arson036_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson036_x264.mp4` |
| 13 | `Arson037_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson037_x264.mp4` |
| 14 | `Arson038_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson038_x264.mp4` |
| 15 | `Arson039_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson039_x264.mp4` |
| 16 | `Arson040_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson040_x264.mp4` |
| 17 | `Arson042_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson042_x264.mp4` |
| 18 | `Arson044_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson044_x264.mp4` |
| 19 | `Arson045_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson045_x264.mp4` |
| 20 | `Arson046_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson046_x264.mp4` |
| 21 | `Arson047_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson047_x264.mp4` |
| 22 | `Arson048_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson048_x264.mp4` |
| 23 | `Arson049_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson049_x264.mp4` |
| 24 | `Arson050_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson050_x264.mp4` |
| 25 | `Arson051_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson051_x264.mp4` |
| 26 | `Arson052_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson052_x264.mp4` |
| 27 | `Arson053_x264.mp4` | `Anomaly_Train` | `videos/Arson/Arson053_x264.mp4` |

### Class: `Assault`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 30
- **Target Selection (Max 30)**: 30 videos

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Assault022_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault022_x264.mp4` |
| 2 | `Assault023_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault023_x264.mp4` |
| 3 | `Assault024_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault024_x264.mp4` |
| 4 | `Assault025_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault025_x264.mp4` |
| 5 | `Assault026_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault026_x264.mp4` |
| 6 | `Assault027_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault027_x264.mp4` |
| 7 | `Assault028_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault028_x264.mp4` |
| 8 | `Assault029_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault029_x264.mp4` |
| 9 | `Assault030_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault030_x264.mp4` |
| 10 | `Assault031_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault031_x264.mp4` |
| 11 | `Assault032_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault032_x264.mp4` |
| 12 | `Assault033_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault033_x264.mp4` |
| 13 | `Assault034_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault034_x264.mp4` |
| 14 | `Assault035_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault035_x264.mp4` |
| 15 | `Assault036_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault036_x264.mp4` |
| 16 | `Assault037_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault037_x264.mp4` |
| 17 | `Assault038_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault038_x264.mp4` |
| 18 | `Assault039_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault039_x264.mp4` |
| 19 | `Assault040_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault040_x264.mp4` |
| 20 | `Assault041_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault041_x264.mp4` |
| 21 | `Assault042_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault042_x264.mp4` |
| 22 | `Assault044_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault044_x264.mp4` |
| 23 | `Assault045_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault045_x264.mp4` |
| 24 | `Assault046_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault046_x264.mp4` |
| 25 | `Assault047_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault047_x264.mp4` |
| 26 | `Assault048_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault048_x264.mp4` |
| 27 | `Assault049_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault049_x264.mp4` |
| 28 | `Assault050_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault050_x264.mp4` |
| 29 | `Assault051_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault051_x264.mp4` |
| 30 | `Assault052_x264.mp4` | `Anomaly_Train` | `videos/Assault/Assault052_x264.mp4` |

### Class: `Burglary`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 70
- **Target Selection (Max 30)**: 30 videos

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Burglary022_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary022_x264.mp4` |
| 2 | `Burglary023_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary023_x264.mp4` |
| 3 | `Burglary025_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary025_x264.mp4` |
| 4 | `Burglary026_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary026_x264.mp4` |
| 5 | `Burglary027_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary027_x264.mp4` |
| 6 | `Burglary028_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary028_x264.mp4` |
| 7 | `Burglary029_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary029_x264.mp4` |
| 8 | `Burglary030_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary030_x264.mp4` |
| 9 | `Burglary031_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary031_x264.mp4` |
| 10 | `Burglary034_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary034_x264.mp4` |
| 11 | `Burglary036_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary036_x264.mp4` |
| 12 | `Burglary038_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary038_x264.mp4` |
| 13 | `Burglary039_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary039_x264.mp4` |
| 14 | `Burglary040_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary040_x264.mp4` |
| 15 | `Burglary041_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary041_x264.mp4` |
| 16 | `Burglary042_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary042_x264.mp4` |
| 17 | `Burglary043_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary043_x264.mp4` |
| 18 | `Burglary044_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary044_x264.mp4` |
| 19 | `Burglary045_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary045_x264.mp4` |
| 20 | `Burglary046_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary046_x264.mp4` |
| 21 | `Burglary047_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary047_x264.mp4` |
| 22 | `Burglary048_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary048_x264.mp4` |
| 23 | `Burglary049_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary049_x264.mp4` |
| 24 | `Burglary050_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary050_x264.mp4` |
| 25 | `Burglary051_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary051_x264.mp4` |
| 26 | `Burglary052_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary052_x264.mp4` |
| 27 | `Burglary053_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary053_x264.mp4` |
| 28 | `Burglary054_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary054_x264.mp4` |
| 29 | `Burglary055_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary055_x264.mp4` |
| 30 | `Burglary056_x264.mp4` | `Anomaly_Train` | `videos/Burglary/Burglary056_x264.mp4` |

### Class: `Explosion`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 19
- **Target Selection (Max 30)**: 19 videos
- **SHORTFALL**: 11 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 11 (e.g., `Explosion021_x264.mp4, Explosion022_x264.mp4, Explosion025_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Explosion023_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion023_x264.mp4` |
| 2 | `Explosion024_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion024_x264.mp4` |
| 3 | `Explosion026_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion026_x264.mp4` |
| 4 | `Explosion030_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion030_x264.mp4` |
| 5 | `Explosion032_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion032_x264.mp4` |
| 6 | `Explosion034_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion034_x264.mp4` |
| 7 | `Explosion037_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion037_x264.mp4` |
| 8 | `Explosion038_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion038_x264.mp4` |
| 9 | `Explosion040_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion040_x264.mp4` |
| 10 | `Explosion041_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion041_x264.mp4` |
| 11 | `Explosion042_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion042_x264.mp4` |
| 12 | `Explosion044_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion044_x264.mp4` |
| 13 | `Explosion045_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion045_x264.mp4` |
| 14 | `Explosion046_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion046_x264.mp4` |
| 15 | `Explosion047_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion047_x264.mp4` |
| 16 | `Explosion048_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion048_x264.mp4` |
| 17 | `Explosion050_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion050_x264.mp4` |
| 18 | `Explosion051_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion051_x264.mp4` |
| 19 | `Explosion052_x264.mp4` | `Anomaly_Train` | `videos/Explosion/Explosion052_x264.mp4` |

### Class: `Fighting`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 27
- **Target Selection (Max 30)**: 27 videos
- **SHORTFALL**: 3 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 3 (e.g., `Fighting033_x264.mp4, Fighting042_x264.mp4, Fighting047_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Fighting022_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting022_x264.mp4` |
| 2 | `Fighting023_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting023_x264.mp4` |
| 3 | `Fighting024_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting024_x264.mp4` |
| 4 | `Fighting025_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting025_x264.mp4` |
| 5 | `Fighting026_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting026_x264.mp4` |
| 6 | `Fighting027_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting027_x264.mp4` |
| 7 | `Fighting028_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting028_x264.mp4` |
| 8 | `Fighting029_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting029_x264.mp4` |
| 9 | `Fighting030_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting030_x264.mp4` |
| 10 | `Fighting031_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting031_x264.mp4` |
| 11 | `Fighting032_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting032_x264.mp4` |
| 12 | `Fighting034_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting034_x264.mp4` |
| 13 | `Fighting035_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting035_x264.mp4` |
| 14 | `Fighting036_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting036_x264.mp4` |
| 15 | `Fighting037_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting037_x264.mp4` |
| 16 | `Fighting038_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting038_x264.mp4` |
| 17 | `Fighting039_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting039_x264.mp4` |
| 18 | `Fighting040_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting040_x264.mp4` |
| 19 | `Fighting041_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting041_x264.mp4` |
| 20 | `Fighting043_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting043_x264.mp4` |
| 21 | `Fighting044_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting044_x264.mp4` |
| 22 | `Fighting045_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting045_x264.mp4` |
| 23 | `Fighting046_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting046_x264.mp4` |
| 24 | `Fighting048_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting048_x264.mp4` |
| 25 | `Fighting049_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting049_x264.mp4` |
| 26 | `Fighting050_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting050_x264.mp4` |
| 27 | `Fighting051_x264.mp4` | `Anomaly_Train` | `videos/Fighting/Fighting051_x264.mp4` |

### Class: `NormalVideos`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 780
- **Target Selection (Max 30)**: 30 videos

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Normal_Videos031_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos031_x264.mp4` |
| 2 | `Normal_Videos032_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos032_x264.mp4` |
| 3 | `Normal_Videos035_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos035_x264.mp4` |
| 4 | `Normal_Videos036_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos036_x264.mp4` |
| 5 | `Normal_Videos037_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos037_x264.mp4` |
| 6 | `Normal_Videos038_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos038_x264.mp4` |
| 7 | `Normal_Videos039_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos039_x264.mp4` |
| 8 | `Normal_Videos040_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos040_x264.mp4` |
| 9 | `Normal_Videos043_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos043_x264.mp4` |
| 10 | `Normal_Videos044_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos044_x264.mp4` |
| 11 | `Normal_Videos045_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos045_x264.mp4` |
| 12 | `Normal_Videos046_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos046_x264.mp4` |
| 13 | `Normal_Videos047_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos047_x264.mp4` |
| 14 | `Normal_Videos049_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos049_x264.mp4` |
| 15 | `Normal_Videos052_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos052_x264.mp4` |
| 16 | `Normal_Videos053_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos053_x264.mp4` |
| 17 | `Normal_Videos054_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos054_x264.mp4` |
| 18 | `Normal_Videos055_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos055_x264.mp4` |
| 19 | `Normal_Videos057_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos057_x264.mp4` |
| 20 | `Normal_Videos058_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos058_x264.mp4` |
| 21 | `Normal_Videos060_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos060_x264.mp4` |
| 22 | `Normal_Videos061_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos061_x264.mp4` |
| 23 | `Normal_Videos062_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos062_x264.mp4` |
| 24 | `Normal_Videos064_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos064_x264.mp4` |
| 25 | `Normal_Videos065_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos065_x264.mp4` |
| 26 | `Normal_Videos066_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos066_x264.mp4` |
| 27 | `Normal_Videos068_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos068_x264.mp4` |
| 28 | `Normal_Videos069_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos069_x264.mp4` |
| 29 | `Normal_Videos071_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos071_x264.mp4` |
| 30 | `Normal_Videos072_x264.mp4` | `Anomaly_Train` | `videos/Training_Normal/Normal_Videos072_x264.mp4` |

### Class: `RoadAccidents`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 118
- **Target Selection (Max 30)**: 30 videos

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `RoadAccidents023_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents023_x264.mp4` |
| 2 | `RoadAccidents024_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents024_x264.mp4` |
| 3 | `RoadAccidents025_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents025_x264.mp4` |
| 4 | `RoadAccidents026_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents026_x264.mp4` |
| 5 | `RoadAccidents027_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents027_x264.mp4` |
| 6 | `RoadAccidents028_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents028_x264.mp4` |
| 7 | `RoadAccidents029_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents029_x264.mp4` |
| 8 | `RoadAccidents030_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents030_x264.mp4` |
| 9 | `RoadAccidents031_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents031_x264.mp4` |
| 10 | `RoadAccidents032_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents032_x264.mp4` |
| 11 | `RoadAccidents033_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents033_x264.mp4` |
| 12 | `RoadAccidents034_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents034_x264.mp4` |
| 13 | `RoadAccidents035_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents035_x264.mp4` |
| 14 | `RoadAccidents036_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents036_x264.mp4` |
| 15 | `RoadAccidents037_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents037_x264.mp4` |
| 16 | `RoadAccidents038_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents038_x264.mp4` |
| 17 | `RoadAccidents039_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents039_x264.mp4` |
| 18 | `RoadAccidents040_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents040_x264.mp4` |
| 19 | `RoadAccidents041_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents041_x264.mp4` |
| 20 | `RoadAccidents042_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents042_x264.mp4` |
| 21 | `RoadAccidents043_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents043_x264.mp4` |
| 22 | `RoadAccidents044_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents044_x264.mp4` |
| 23 | `RoadAccidents046_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents046_x264.mp4` |
| 24 | `RoadAccidents047_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents047_x264.mp4` |
| 25 | `RoadAccidents048_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents048_x264.mp4` |
| 26 | `RoadAccidents049_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents049_x264.mp4` |
| 27 | `RoadAccidents050_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents050_x264.mp4` |
| 28 | `RoadAccidents051_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents051_x264.mp4` |
| 29 | `RoadAccidents052_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents052_x264.mp4` |
| 30 | `RoadAccidents053_x264.mp4` | `Anomaly_Train` | `videos/RoadAccidents/RoadAccidents053_x264.mp4` |

### Class: `Robbery`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 125
- **Target Selection (Max 30)**: 30 videos

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Robbery021_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery021_x264.mp4` |
| 2 | `Robbery022_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery022_x264.mp4` |
| 3 | `Robbery023_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery023_x264.mp4` |
| 4 | `Robbery024_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery024_x264.mp4` |
| 5 | `Robbery025_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery025_x264.mp4` |
| 6 | `Robbery026_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery026_x264.mp4` |
| 7 | `Robbery027_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery027_x264.mp4` |
| 8 | `Robbery028_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery028_x264.mp4` |
| 9 | `Robbery029_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery029_x264.mp4` |
| 10 | `Robbery030_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery030_x264.mp4` |
| 11 | `Robbery031_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery031_x264.mp4` |
| 12 | `Robbery032_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery032_x264.mp4` |
| 13 | `Robbery033_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery033_x264.mp4` |
| 14 | `Robbery034_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery034_x264.mp4` |
| 15 | `Robbery035_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery035_x264.mp4` |
| 16 | `Robbery036_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery036_x264.mp4` |
| 17 | `Robbery037_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery037_x264.mp4` |
| 18 | `Robbery038_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery038_x264.mp4` |
| 19 | `Robbery039_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery039_x264.mp4` |
| 20 | `Robbery040_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery040_x264.mp4` |
| 21 | `Robbery041_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery041_x264.mp4` |
| 22 | `Robbery042_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery042_x264.mp4` |
| 23 | `Robbery043_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery043_x264.mp4` |
| 24 | `Robbery044_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery044_x264.mp4` |
| 25 | `Robbery045_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery045_x264.mp4` |
| 26 | `Robbery046_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery046_x264.mp4` |
| 27 | `Robbery047_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery047_x264.mp4` |
| 28 | `Robbery049_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery049_x264.mp4` |
| 29 | `Robbery051_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery051_x264.mp4` |
| 30 | `Robbery052_x264.mp4` | `Anomaly_Train` | `videos/Robbery/Robbery052_x264.mp4` |

### Class: `Shooting`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 18
- **Target Selection (Max 30)**: 18 videos
- **SHORTFALL**: 12 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 12 (e.g., `Shooting022_x264.mp4, Shooting024_x264.mp4, Shooting026_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Shooting023_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting023_x264.mp4` |
| 2 | `Shooting025_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting025_x264.mp4` |
| 3 | `Shooting027_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting027_x264.mp4` |
| 4 | `Shooting029_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting029_x264.mp4` |
| 5 | `Shooting030_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting030_x264.mp4` |
| 6 | `Shooting031_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting031_x264.mp4` |
| 7 | `Shooting036_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting036_x264.mp4` |
| 8 | `Shooting038_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting038_x264.mp4` |
| 9 | `Shooting039_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting039_x264.mp4` |
| 10 | `Shooting040_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting040_x264.mp4` |
| 11 | `Shooting041_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting041_x264.mp4` |
| 12 | `Shooting042_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting042_x264.mp4` |
| 13 | `Shooting044_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting044_x264.mp4` |
| 14 | `Shooting050_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting050_x264.mp4` |
| 15 | `Shooting051_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting051_x264.mp4` |
| 16 | `Shooting052_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting052_x264.mp4` |
| 17 | `Shooting053_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting053_x264.mp4` |
| 18 | `Shooting054_x264.mp4` | `Anomaly_Train` | `videos/Shooting/Shooting054_x264.mp4` |

### Class: `Shoplifting`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 20
- **Target Selection (Max 30)**: 20 videos
- **SHORTFALL**: 10 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 10 (e.g., `Shoplifting027_x264.mp4, Shoplifting028_x264.mp4, Shoplifting029_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Shoplifting024_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting024_x264.mp4` |
| 2 | `Shoplifting025_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting025_x264.mp4` |
| 3 | `Shoplifting026_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting026_x264.mp4` |
| 4 | `Shoplifting030_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting030_x264.mp4` |
| 5 | `Shoplifting032_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting032_x264.mp4` |
| 6 | `Shoplifting036_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting036_x264.mp4` |
| 7 | `Shoplifting038_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting038_x264.mp4` |
| 8 | `Shoplifting040_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting040_x264.mp4` |
| 9 | `Shoplifting041_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting041_x264.mp4` |
| 10 | `Shoplifting042_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting042_x264.mp4` |
| 11 | `Shoplifting043_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting043_x264.mp4` |
| 12 | `Shoplifting045_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting045_x264.mp4` |
| 13 | `Shoplifting047_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting047_x264.mp4` |
| 14 | `Shoplifting048_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting048_x264.mp4` |
| 15 | `Shoplifting050_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting050_x264.mp4` |
| 16 | `Shoplifting051_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting051_x264.mp4` |
| 17 | `Shoplifting052_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting052_x264.mp4` |
| 18 | `Shoplifting053_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting053_x264.mp4` |
| 19 | `Shoplifting054_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting054_x264.mp4` |
| 20 | `Shoplifting055_x264.mp4` | `Anomaly_Train` | `videos/Shoplifting/Shoplifting055_x264.mp4` |

### Class: `Stealing`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 76
- **Target Selection (Max 30)**: 30 videos

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Stealing023_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing023_x264.mp4` |
| 2 | `Stealing024_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing024_x264.mp4` |
| 3 | `Stealing025_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing025_x264.mp4` |
| 4 | `Stealing026_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing026_x264.mp4` |
| 5 | `Stealing027_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing027_x264.mp4` |
| 6 | `Stealing028_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing028_x264.mp4` |
| 7 | `Stealing029_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing029_x264.mp4` |
| 8 | `Stealing030_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing030_x264.mp4` |
| 9 | `Stealing031_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing031_x264.mp4` |
| 10 | `Stealing032_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing032_x264.mp4` |
| 11 | `Stealing035_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing035_x264.mp4` |
| 12 | `Stealing037_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing037_x264.mp4` |
| 13 | `Stealing042_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing042_x264.mp4` |
| 14 | `Stealing043_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing043_x264.mp4` |
| 15 | `Stealing044_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing044_x264.mp4` |
| 16 | `Stealing045_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing045_x264.mp4` |
| 17 | `Stealing046_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing046_x264.mp4` |
| 18 | `Stealing047_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing047_x264.mp4` |
| 19 | `Stealing048_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing048_x264.mp4` |
| 20 | `Stealing049_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing049_x264.mp4` |
| 21 | `Stealing050_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing050_x264.mp4` |
| 22 | `Stealing051_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing051_x264.mp4` |
| 23 | `Stealing052_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing052_x264.mp4` |
| 24 | `Stealing053_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing053_x264.mp4` |
| 25 | `Stealing054_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing054_x264.mp4` |
| 26 | `Stealing055_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing055_x264.mp4` |
| 27 | `Stealing057_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing057_x264.mp4` |
| 28 | `Stealing059_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing059_x264.mp4` |
| 29 | `Stealing060_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing060_x264.mp4` |
| 30 | `Stealing061_x264.mp4` | `Anomaly_Train` | `videos/Stealing/Stealing061_x264.mp4` |

### Class: `Vandalism`
- **Local Existing**: 20 videos
- **Verified Available Training Candidates**: 28
- **Target Selection (Max 30)**: 28 videos
- **SHORTFALL**: 2 video(s) missing to reach 30 additional training videos.
- **Protected Test Videos Not Selected**: 2 (e.g., `Vandalism028_x264.mp4, Vandalism036_x264.mp4`...)

| # | Video Filename | Official Split | Source Identifier (`mteb/ucf-crime`) |
| :--- | :--- | :---: | :--- |
| 1 | `Vandalism021_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism021_x264.mp4` |
| 2 | `Vandalism022_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism022_x264.mp4` |
| 3 | `Vandalism023_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism023_x264.mp4` |
| 4 | `Vandalism024_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism024_x264.mp4` |
| 5 | `Vandalism025_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism025_x264.mp4` |
| 6 | `Vandalism026_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism026_x264.mp4` |
| 7 | `Vandalism027_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism027_x264.mp4` |
| 8 | `Vandalism029_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism029_x264.mp4` |
| 9 | `Vandalism030_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism030_x264.mp4` |
| 10 | `Vandalism031_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism031_x264.mp4` |
| 11 | `Vandalism032_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism032_x264.mp4` |
| 12 | `Vandalism033_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism033_x264.mp4` |
| 13 | `Vandalism034_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism034_x264.mp4` |
| 14 | `Vandalism035_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism035_x264.mp4` |
| 15 | `Vandalism037_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism037_x264.mp4` |
| 16 | `Vandalism038_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism038_x264.mp4` |
| 17 | `Vandalism039_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism039_x264.mp4` |
| 18 | `Vandalism040_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism040_x264.mp4` |
| 19 | `Vandalism041_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism041_x264.mp4` |
| 20 | `Vandalism042_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism042_x264.mp4` |
| 21 | `Vandalism043_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism043_x264.mp4` |
| 22 | `Vandalism044_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism044_x264.mp4` |
| 23 | `Vandalism045_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism045_x264.mp4` |
| 24 | `Vandalism046_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism046_x264.mp4` |
| 25 | `Vandalism047_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism047_x264.mp4` |
| 26 | `Vandalism048_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism048_x264.mp4` |
| 27 | `Vandalism049_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism049_x264.mp4` |
| 28 | `Vandalism050_x264.mp4` | `Anomaly_Train` | `videos/Vandalism/Vandalism050_x264.mp4` |

---

## 6. Recommended Next Steps for Implementation

1. **Accept Honest Class Caps or Multi-Source Expansion**:
   - For the 6 classes with abundance (Assault, Burglary, NormalVideos, RoadAccidents, Robbery, Stealing), add 30 videos as planned.
   - For the 8 restricted classes (Explosion, Shooting, Shoplifting, Abuse, Arrest, Arson, Fighting, Vandalism), either:
     - **Option A (UCF-Crime Only)**: Ingest all available official training videos (e.g., +19 for Explosion, +18 for Shooting, +27 for Fighting), accepting class totals between 38 and 50.
     - **Option B (Multi-Dataset Augmentation)**: Supplement shortfalls using secondary datasets identified in `dataset_expansion_plan.md` (e.g., RWF-2000 for Fighting, Kaggle Weapon Detection for Shooting, XD-Violence for Explosion).
2. **Batch Downloader Architecture**:
   - Implement a download script with hash verification (`sha256`) and download retry logic.
   - Download directly into a staging folder `backend/training/experiments/full14_expanded/raw/` to keep the current `full14_v1/raw/` 280-video dataset untouched.
3. **Zero Impact on Production**:
   - The production model `best_cnn_model.h5` and Top-3 inference pipeline remain active and unaffected.