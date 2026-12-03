# VioDetect-CNN: Expanded Dataset Split Integrity Audit

> **Audit Date**: 2026-11-01  
> **Audited Manifests**: `dataset_manifest.json`, `temporal_gru_v1/manifest.json`, `full14_expanded/manifest.json`  
> **Scope**: Read-only verification of dataset partition integrity, baseline preservation, and split assignment adherence  
> **Final Verdict**: **FAIL (CRITICAL SPLIT LEAKAGE & RE-PARTITION DETECTED)**

---

## Executive Summary

This audit evaluated the split assignments for the combined 654-video dataset (280 baseline videos + 374 expanded videos) prepared under `backend/training/experiments/full14_expanded/dataset/`.

### Final Verdict: **FAIL**

The dataset preparation script (`prepare_combined_dataset.py`) did not preserve original baseline split boundaries. Instead, it pooled all 654 videos together and executed a global random 70% / 15% / 15% shuffle. Consequently:
1. **Original Baseline Partition Dismantled**: Only **142 of 280** baseline videos (50.7%) retained their original split. **138 baseline videos** (49.3%) were shifted across partitions.
2. **Severe Test-to-Train Data Leakage**: **33 of the 43 original held-out test videos** (76.7%) were reassigned to the **training set**. Training on these benchmark test videos would cause catastrophic evaluation bias.
3. **Misplacement of Official Training Videos**: All 374 newly downloaded videos originated from the official UCF-Crime `Anomaly_Train` partition. Instead of augmenting the training set exclusively (intended: 374 train), **52 videos were placed into validation** and **52 videos into testing**.
4. **Discrepancy Against Intended Split**: The current dataset contains **453 train / 93 val / 108 test** videos, whereas the intended architecture was **569 train / 42 val / 43 test** videos.

---

## 1. Direct Answers to Audit Questions

### Question 1: Were the original 195 training, 42 validation, and 43 test videos preserved in their original splits?
**Answer: NO.**
- Only **142 out of 280** baseline videos remained in their designated split.
- **138 baseline videos were reassigned** to different splits due to the global random 70/15/15 reshuffle.

### Question 2: Were all 374 newly downloaded videos from official Anomaly_Train assigned exclusively to training?
**Answer: NO.**
- Only **270 of 374** new videos were assigned to training.
- **52 new videos** were assigned to validation.
- **52 new videos** were assigned to test.

### Question 3: Did any original baseline test video enter the new training or validation split?
**Answer: YES (CRITICAL VIOLATION).**
- **33 baseline test videos** entered the new **training split**.
- **1 baseline test video** entered the new **validation split**.
- Only **9 of the 43 original test videos** remained in the test split.

### Question 4: Are the reported 453/93/108 counts produced by randomly splitting all 654 videos?
**Answer: YES.**
- `prepare_combined_dataset.py` collected all 280 baseline videos and 374 expanded videos into a single list of 654 videos per class, sorted by name, and shuffled them with `seed=42`.
- A 70% / 15% / 15% ratio was applied across the pooled 654 videos, resulting in 453 training, 93 validation, and 108 test videos.

### Question 5: Are there any duplicate source videos across splits?
**Answer: NO.**
- Every video ID appears in exactly **one** split partition. There is **zero frame leakage** across splits for any individual video.
- There is also **zero video overlap** between the baseline 280 videos and the expanded 374 videos.

---

## 2. Intended vs. Current Split Architecture

| Split Component | Baseline (full14_v1) | Expanded Addition | Intended Split | Current Actual Split | Variance / Discrepancy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Training** | 195 | +374 (All Anomaly_Train) | **569** (87.0%) | **453** (69.3%) | **-116 videos** (Under-allocated) |
| **Validation** | 42 | +0 (Locked) | **42** (6.4%) | **93** (14.2%) | **+51 videos** (Over-allocated) |
| **Testing (Benchmark)** | 43 | +0 (Locked) | **43** (6.6%) | **108** (16.5%) | **+65 videos** (Over-allocated) |
| **Total Videos** | **280** | **+374** | **654** (100.0%) | **654** (100.0%) | **0** |

### Root Cause Explanation
In `prepare_combined_dataset.py` (lines 137-148), all videos from both directories were pooled into a single list per class and shuffled:
```python
class_videos = list(sorted(videos_by_class[cls], key=lambda x: x["path"].name))
rng.shuffle(class_videos)
n_total = len(class_videos)
n_train = int(round(n_total * TRAIN_RATIO))
n_val = int(round(n_total * VAL_RATIO))
splits_map = {"train": class_videos[:n_train], "validation": class_videos[n_train:n_train+n_val], "test": class_videos[n_train+n_val:]}
```
Because `videos_by_class` merged both baseline and expanded sources before partitioning, the shuffle scrambled the original held-out test/validation sets and dispersed the new training videos across all splits.

---

## 3. Actual Source-Level Split Counts

| Source Collection | Official Role | Train | Validation | Test | Total |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `baseline_full14_v1` | Pre-existing 280-video corpus | 183 | 41 | 56 | 280 |
| `expanded_full14_expanded` | UCF-Crime Anomaly_Train additions | 270 | 52 | 52 | 374 |
| **Combined Dataset** | **Current Total** | **453** | **93** | **108** | **654** |

### Baseline Video Transition Matrix
Shows where the original 280 baseline videos ended up in the current dataset:

| Original Baseline Split | Destination: Train | Destination: Validation | Destination: Test | Original Total | Preserved | Reassigned |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original Train** (195) | **126** | 33 | 36 | 195 | 126 (64.6%) | 69 (35.4%) |
| **Original Validation** (42) | 24 | **7** | 11 | 42 | 7 (16.7%) | 35 (83.3%) |
| **Original Test** (43) | **33** (LEAK) | **1** (LEAK) | **9** | 43 | 9 (20.9%) | 34 (79.1%) |
| **Total** | 183 | 41 | 56 | 280 | 142 (50.7%) | 138 (49.3%) |

---

## 4. Violations and Risk Assessment

### Critical Risk 1: Benchmark Contamination (33 Test Videos in Training)
The 43 baseline test videos served as the fixed, unbiased held-out benchmark for all previous evaluations (e.g., baseline CNN, GRU, multi-head aggregation).
Reassigning **33 test videos to training** means a model trained on this dataset will memorize those exact scenes, leading to artificial, inflated test scores and complete loss of comparability against baseline results.

**Leaked Test Videos Assigned to Training (33 videos):**
- `Abuse001_x264.mp4` (Abuse)
- `Abuse004_x264.mp4` (Abuse)
- `Arrest007_x264.mp4` (Arrest)
- `Arrest018_x264.mp4` (Arrest)
- `Arrest020_x264.mp4` (Arrest)
- `Arson005_x264.mp4` (Arson)
- `Arson013_x264.mp4` (Arson)
- `Arson020_x264.mp4` (Arson)
- `Assault002_x264.mp4` (Assault)
- `Assault003_x264.mp4` (Assault)
- `Assault008_x264.mp4` (Assault)
- `Burglary006_x264.mp4` (Burglary)
- `Burglary018_x264.mp4` (Burglary)
- `Burglary020_x264.mp4` (Burglary)
- `Explosion011_x264.mp4` (Explosion)
- `Explosion019_x264.mp4` (Explosion)
- `Fighting006_x264.mp4` (Fighting)
- `Fighting017_x264.mp4` (Fighting)
- `Fighting018_x264.mp4` (Fighting)
- `Normal_Videos004_x264.mp4` (NormalVideos)
- `Normal_Videos011_x264.mp4` (NormalVideos)
- `Normal_Videos013_x264.mp4` (NormalVideos)
- `Normal_Videos026_x264.mp4` (NormalVideos)
- `Robbery005_x264.mp4` (Robbery)
- `Shooting004_x264.mp4` (Shooting)
- `Shooting008_x264.mp4` (Shooting)
- `Shooting020_x264.mp4` (Shooting)
- `Shoplifting004_x264.mp4` (Shoplifting)
- `Shoplifting013_x264.mp4` (Shoplifting)
- `Shoplifting019_x264.mp4` (Shoplifting)
- `Stealing014_x264.mp4` (Stealing)
- `Stealing016_x264.mp4` (Stealing)
- `Stealing022_x264.mp4` (Stealing)

**Leaked Test Video Assigned to Validation (1 video):**
- `Vandalism015_x264.mp4` (Vandalism)

### High Risk 2: Validation Set Instability (24 Val Videos in Training)
24 original validation videos were shifted to training, and 11 shifted to test, leaving only 7 original validation videos in place. This disrupts validation monitoring and model selection.

### High Risk 3: Training-Only Videos in Benchmark Sets (104 Videos)
The 374 downloaded videos are certified members of UCF-Crime's official `Anomaly_Train` split. Placing 52 in validation and 52 in test mixes official training data into test sets, violating official UCF-Crime benchmark standards.

---

## 5. Baseline Video IDs and Assignments (All 280 Videos)

| # | Video Filename | Class | Original Split | Current Split | Integrity Status |
| :-: | :--- | :--- | :---: | :---: | :---: |
| 1 | `Abuse001_x264.mp4` | Abuse | test | train | VIOLATION (test -> train) |
| 2 | `Abuse002_x264.mp4` | Abuse | train | test | VIOLATION (train -> test) |
| 3 | `Abuse003_x264.mp4` | Abuse | validation | validation | PRESERVED |
| 4 | `Abuse004_x264.mp4` | Abuse | test | train | VIOLATION (test -> train) |
| 5 | `Abuse005_x264.mp4` | Abuse | train | train | PRESERVED |
| 6 | `Abuse006_x264.mp4` | Abuse | train | validation | VIOLATION (train -> validation) |
| 7 | `Abuse007_x264.mp4` | Abuse | train | test | VIOLATION (train -> test) |
| 8 | `Abuse008_x264.mp4` | Abuse | validation | test | VIOLATION (validation -> test) |
| 9 | `Abuse009_x264.mp4` | Abuse | test | test | PRESERVED |
| 10 | `Abuse010_x264.mp4` | Abuse | train | train | PRESERVED |
| 11 | `Abuse011_x264.mp4` | Abuse | train | train | PRESERVED |
| 12 | `Abuse012_x264.mp4` | Abuse | train | train | PRESERVED |
| 13 | `Abuse013_x264.mp4` | Abuse | train | train | PRESERVED |
| 14 | `Abuse014_x264.mp4` | Abuse | train | train | PRESERVED |
| 15 | `Abuse015_x264.mp4` | Abuse | train | test | VIOLATION (train -> test) |
| 16 | `Abuse016_x264.mp4` | Abuse | train | test | VIOLATION (train -> test) |
| 17 | `Abuse017_x264.mp4` | Abuse | validation | train | VIOLATION (validation -> train) |
| 18 | `Abuse018_x264.mp4` | Abuse | train | test | VIOLATION (train -> test) |
| 19 | `Abuse019_x264.mp4` | Abuse | train | train | PRESERVED |
| 20 | `Abuse020_x264.mp4` | Abuse | train | train | PRESERVED |
| 21 | `Arrest001_x264.mp4` | Arrest | train | train | PRESERVED |
| 22 | `Arrest002_x264.mp4` | Arrest | train | train | PRESERVED |
| 23 | `Arrest003_x264.mp4` | Arrest | train | test | VIOLATION (train -> test) |
| 24 | `Arrest004_x264.mp4` | Arrest | train | train | PRESERVED |
| 25 | `Arrest005_x264.mp4` | Arrest | train | validation | VIOLATION (train -> validation) |
| 26 | `Arrest006_x264.mp4` | Arrest | train | test | VIOLATION (train -> test) |
| 27 | `Arrest007_x264.mp4` | Arrest | test | train | VIOLATION (test -> train) |
| 28 | `Arrest008_x264.mp4` | Arrest | validation | test | VIOLATION (validation -> test) |
| 29 | `Arrest009_x264.mp4` | Arrest | train | train | PRESERVED |
| 30 | `Arrest010_x264.mp4` | Arrest | train | train | PRESERVED |
| 31 | `Arrest011_x264.mp4` | Arrest | train | train | PRESERVED |
| 32 | `Arrest012_x264.mp4` | Arrest | train | train | PRESERVED |
| 33 | `Arrest013_x264.mp4` | Arrest | train | validation | VIOLATION (train -> validation) |
| 34 | `Arrest014_x264.mp4` | Arrest | validation | train | VIOLATION (validation -> train) |
| 35 | `Arrest015_x264.mp4` | Arrest | train | validation | VIOLATION (train -> validation) |
| 36 | `Arrest016_x264.mp4` | Arrest | validation | train | VIOLATION (validation -> train) |
| 37 | `Arrest017_x264.mp4` | Arrest | train | train | PRESERVED |
| 38 | `Arrest018_x264.mp4` | Arrest | test | train | VIOLATION (test -> train) |
| 39 | `Arrest019_x264.mp4` | Arrest | train | test | VIOLATION (train -> test) |
| 40 | `Arrest020_x264.mp4` | Arrest | test | train | VIOLATION (test -> train) |
| 41 | `Arson001_x264.mp4` | Arson | train | train | PRESERVED |
| 42 | `Arson002_x264.mp4` | Arson | validation | train | VIOLATION (validation -> train) |
| 43 | `Arson003_x264.mp4` | Arson | train | train | PRESERVED |
| 44 | `Arson005_x264.mp4` | Arson | test | train | VIOLATION (test -> train) |
| 45 | `Arson006_x264.mp4` | Arson | train | test | VIOLATION (train -> test) |
| 46 | `Arson007_x264.mp4` | Arson | train | train | PRESERVED |
| 47 | `Arson008_x264.mp4` | Arson | train | train | PRESERVED |
| 48 | `Arson009_x264.mp4` | Arson | train | train | PRESERVED |
| 49 | `Arson010_x264.mp4` | Arson | validation | validation | PRESERVED |
| 50 | `Arson011_x264.mp4` | Arson | train | validation | VIOLATION (train -> validation) |
| 51 | `Arson012_x264.mp4` | Arson | train | train | PRESERVED |
| 52 | `Arson013_x264.mp4` | Arson | test | train | VIOLATION (test -> train) |
| 53 | `Arson014_x264.mp4` | Arson | train | train | PRESERVED |
| 54 | `Arson015_x264.mp4` | Arson | train | test | VIOLATION (train -> test) |
| 55 | `Arson016_x264.mp4` | Arson | train | train | PRESERVED |
| 56 | `Arson017_x264.mp4` | Arson | train | validation | VIOLATION (train -> validation) |
| 57 | `Arson018_x264.mp4` | Arson | train | validation | VIOLATION (train -> validation) |
| 58 | `Arson019_x264.mp4` | Arson | validation | test | VIOLATION (validation -> test) |
| 59 | `Arson020_x264.mp4` | Arson | test | train | VIOLATION (test -> train) |
| 60 | `Arson021_x264.mp4` | Arson | train | train | PRESERVED |
| 61 | `Assault001_x264.mp4` | Assault | train | test | VIOLATION (train -> test) |
| 62 | `Assault002_x264.mp4` | Assault | test | train | VIOLATION (test -> train) |
| 63 | `Assault003_x264.mp4` | Assault | test | train | VIOLATION (test -> train) |
| 64 | `Assault004_x264.mp4` | Assault | train | train | PRESERVED |
| 65 | `Assault005_x264.mp4` | Assault | train | train | PRESERVED |
| 66 | `Assault006_x264.mp4` | Assault | train | train | PRESERVED |
| 67 | `Assault007_x264.mp4` | Assault | train | validation | VIOLATION (train -> validation) |
| 68 | `Assault008_x264.mp4` | Assault | test | train | VIOLATION (test -> train) |
| 69 | `Assault009_x264.mp4` | Assault | train | train | PRESERVED |
| 70 | `Assault010_x264.mp4` | Assault | validation | validation | PRESERVED |
| 71 | `Assault011_x264.mp4` | Assault | train | test | VIOLATION (train -> test) |
| 72 | `Assault012_x264.mp4` | Assault | train | test | VIOLATION (train -> test) |
| 73 | `Assault013_x264.mp4` | Assault | train | validation | VIOLATION (train -> validation) |
| 74 | `Assault014_x264.mp4` | Assault | validation | train | VIOLATION (validation -> train) |
| 75 | `Assault015_x264.mp4` | Assault | train | train | PRESERVED |
| 76 | `Assault016_x264.mp4` | Assault | train | train | PRESERVED |
| 77 | `Assault017_x264.mp4` | Assault | train | test | VIOLATION (train -> test) |
| 78 | `Assault018_x264.mp4` | Assault | train | train | PRESERVED |
| 79 | `Assault019_x264.mp4` | Assault | train | train | PRESERVED |
| 80 | `Assault020_x264.mp4` | Assault | validation | validation | PRESERVED |
| 81 | `Burglary001_x264.mp4` | Burglary | train | validation | VIOLATION (train -> validation) |
| 82 | `Burglary002_x264.mp4` | Burglary | train | validation | VIOLATION (train -> validation) |
| 83 | `Burglary003_x264.mp4` | Burglary | train | train | PRESERVED |
| 84 | `Burglary004_x264.mp4` | Burglary | train | train | PRESERVED |
| 85 | `Burglary005_x264.mp4` | Burglary | train | test | VIOLATION (train -> test) |
| 86 | `Burglary006_x264.mp4` | Burglary | test | train | VIOLATION (test -> train) |
| 87 | `Burglary007_x264.mp4` | Burglary | train | train | PRESERVED |
| 88 | `Burglary008_x264.mp4` | Burglary | validation | test | VIOLATION (validation -> test) |
| 89 | `Burglary009_x264.mp4` | Burglary | train | train | PRESERVED |
| 90 | `Burglary010_x264.mp4` | Burglary | train | train | PRESERVED |
| 91 | `Burglary011_x264.mp4` | Burglary | train | train | PRESERVED |
| 92 | `Burglary012_x264.mp4` | Burglary | train | train | PRESERVED |
| 93 | `Burglary013_x264.mp4` | Burglary | train | train | PRESERVED |
| 94 | `Burglary014_x264.mp4` | Burglary | train | train | PRESERVED |
| 95 | `Burglary015_x264.mp4` | Burglary | train | test | VIOLATION (train -> test) |
| 96 | `Burglary016_x264.mp4` | Burglary | train | test | VIOLATION (train -> test) |
| 97 | `Burglary017_x264.mp4` | Burglary | validation | train | VIOLATION (validation -> train) |
| 98 | `Burglary018_x264.mp4` | Burglary | test | train | VIOLATION (test -> train) |
| 99 | `Burglary019_x264.mp4` | Burglary | validation | train | VIOLATION (validation -> train) |
| 100 | `Burglary020_x264.mp4` | Burglary | test | train | VIOLATION (test -> train) |
| 101 | `Explosion001_x264.mp4` | Explosion | train | train | PRESERVED |
| 102 | `Explosion002_x264.mp4` | Explosion | train | train | PRESERVED |
| 103 | `Explosion003_x264.mp4` | Explosion | train | train | PRESERVED |
| 104 | `Explosion004_x264.mp4` | Explosion | train | train | PRESERVED |
| 105 | `Explosion005_x264.mp4` | Explosion | train | train | PRESERVED |
| 106 | `Explosion006_x264.mp4` | Explosion | train | validation | VIOLATION (train -> validation) |
| 107 | `Explosion007_x264.mp4` | Explosion | test | test | PRESERVED |
| 108 | `Explosion008_x264.mp4` | Explosion | train | validation | VIOLATION (train -> validation) |
| 109 | `Explosion009_x264.mp4` | Explosion | train | test | VIOLATION (train -> test) |
| 110 | `Explosion010_x264.mp4` | Explosion | train | train | PRESERVED |
| 111 | `Explosion011_x264.mp4` | Explosion | test | train | VIOLATION (test -> train) |
| 112 | `Explosion012_x264.mp4` | Explosion | train | train | PRESERVED |
| 113 | `Explosion013_x264.mp4` | Explosion | train | test | VIOLATION (train -> test) |
| 114 | `Explosion014_x264.mp4` | Explosion | train | train | PRESERVED |
| 115 | `Explosion015_x264.mp4` | Explosion | train | validation | VIOLATION (train -> validation) |
| 116 | `Explosion016_x264.mp4` | Explosion | validation | test | VIOLATION (validation -> test) |
| 117 | `Explosion017_x264.mp4` | Explosion | validation | train | VIOLATION (validation -> train) |
| 118 | `Explosion018_x264.mp4` | Explosion | train | train | PRESERVED |
| 119 | `Explosion019_x264.mp4` | Explosion | test | train | VIOLATION (test -> train) |
| 120 | `Explosion020_x264.mp4` | Explosion | validation | train | VIOLATION (validation -> train) |
| 121 | `Fighting002_x264.mp4` | Fighting | train | train | PRESERVED |
| 122 | `Fighting003_x264.mp4` | Fighting | validation | train | VIOLATION (validation -> train) |
| 123 | `Fighting004_x264.mp4` | Fighting | validation | train | VIOLATION (validation -> train) |
| 124 | `Fighting005_x264.mp4` | Fighting | train | test | VIOLATION (train -> test) |
| 125 | `Fighting006_x264.mp4` | Fighting | test | train | VIOLATION (test -> train) |
| 126 | `Fighting007_x264.mp4` | Fighting | train | train | PRESERVED |
| 127 | `Fighting008_x264.mp4` | Fighting | train | train | PRESERVED |
| 128 | `Fighting009_x264.mp4` | Fighting | train | train | PRESERVED |
| 129 | `Fighting010_x264.mp4` | Fighting | train | train | PRESERVED |
| 130 | `Fighting011_x264.mp4` | Fighting | train | test | VIOLATION (train -> test) |
| 131 | `Fighting012_x264.mp4` | Fighting | train | validation | VIOLATION (train -> validation) |
| 132 | `Fighting013_x264.mp4` | Fighting | train | train | PRESERVED |
| 133 | `Fighting014_x264.mp4` | Fighting | train | test | VIOLATION (train -> test) |
| 134 | `Fighting015_x264.mp4` | Fighting | validation | test | VIOLATION (validation -> test) |
| 135 | `Fighting016_x264.mp4` | Fighting | train | train | PRESERVED |
| 136 | `Fighting017_x264.mp4` | Fighting | test | train | VIOLATION (test -> train) |
| 137 | `Fighting018_x264.mp4` | Fighting | test | train | VIOLATION (test -> train) |
| 138 | `Fighting019_x264.mp4` | Fighting | train | train | PRESERVED |
| 139 | `Fighting020_x264.mp4` | Fighting | train | test | VIOLATION (train -> test) |
| 140 | `Fighting021_x264.mp4` | Fighting | train | train | PRESERVED |
| 141 | `Normal_Videos001_x264.mp4` | NormalVideos | train | test | VIOLATION (train -> test) |
| 142 | `Normal_Videos002_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 143 | `Normal_Videos004_x264.mp4` | NormalVideos | test | train | VIOLATION (test -> train) |
| 144 | `Normal_Videos005_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 145 | `Normal_Videos007_x264.mp4` | NormalVideos | train | test | VIOLATION (train -> test) |
| 146 | `Normal_Videos008_x264.mp4` | NormalVideos | validation | train | VIOLATION (validation -> train) |
| 147 | `Normal_Videos009_x264.mp4` | NormalVideos | train | validation | VIOLATION (train -> validation) |
| 148 | `Normal_Videos011_x264.mp4` | NormalVideos | test | train | VIOLATION (test -> train) |
| 149 | `Normal_Videos012_x264.mp4` | NormalVideos | validation | test | VIOLATION (validation -> test) |
| 150 | `Normal_Videos013_x264.mp4` | NormalVideos | test | train | VIOLATION (test -> train) |
| 151 | `Normal_Videos016_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 152 | `Normal_Videos017_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 153 | `Normal_Videos020_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 154 | `Normal_Videos021_x264.mp4` | NormalVideos | train | validation | VIOLATION (train -> validation) |
| 155 | `Normal_Videos022_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 156 | `Normal_Videos023_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 157 | `Normal_Videos026_x264.mp4` | NormalVideos | test | train | VIOLATION (test -> train) |
| 158 | `Normal_Videos028_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 159 | `Normal_Videos029_x264.mp4` | NormalVideos | train | train | PRESERVED |
| 160 | `Normal_Videos030_x264.mp4` | NormalVideos | validation | test | VIOLATION (validation -> test) |
| 161 | `RoadAccidents001_x264.mp4` | RoadAccidents | validation | validation | PRESERVED |
| 162 | `RoadAccidents002_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 163 | `RoadAccidents003_x264.mp4` | RoadAccidents | train | validation | VIOLATION (train -> validation) |
| 164 | `RoadAccidents004_x264.mp4` | RoadAccidents | train | test | VIOLATION (train -> test) |
| 165 | `RoadAccidents005_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 166 | `RoadAccidents006_x264.mp4` | RoadAccidents | test | test | PRESERVED |
| 167 | `RoadAccidents007_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 168 | `RoadAccidents008_x264.mp4` | RoadAccidents | validation | train | VIOLATION (validation -> train) |
| 169 | `RoadAccidents009_x264.mp4` | RoadAccidents | train | validation | VIOLATION (train -> validation) |
| 170 | `RoadAccidents010_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 171 | `RoadAccidents011_x264.mp4` | RoadAccidents | validation | validation | PRESERVED |
| 172 | `RoadAccidents012_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 173 | `RoadAccidents013_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 174 | `RoadAccidents014_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 175 | `RoadAccidents015_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 176 | `RoadAccidents016_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 177 | `RoadAccidents017_x264.mp4` | RoadAccidents | test | test | PRESERVED |
| 178 | `RoadAccidents018_x264.mp4` | RoadAccidents | test | test | PRESERVED |
| 179 | `RoadAccidents019_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 180 | `RoadAccidents020_x264.mp4` | RoadAccidents | train | train | PRESERVED |
| 181 | `Robbery001_x264.mp4` | Robbery | train | train | PRESERVED |
| 182 | `Robbery002_x264.mp4` | Robbery | train | test | VIOLATION (train -> test) |
| 183 | `Robbery003_x264.mp4` | Robbery | train | validation | VIOLATION (train -> validation) |
| 184 | `Robbery004_x264.mp4` | Robbery | train | train | PRESERVED |
| 185 | `Robbery005_x264.mp4` | Robbery | test | train | VIOLATION (test -> train) |
| 186 | `Robbery006_x264.mp4` | Robbery | validation | train | VIOLATION (validation -> train) |
| 187 | `Robbery007_x264.mp4` | Robbery | train | validation | VIOLATION (train -> validation) |
| 188 | `Robbery008_x264.mp4` | Robbery | train | train | PRESERVED |
| 189 | `Robbery009_x264.mp4` | Robbery | validation | train | VIOLATION (validation -> train) |
| 190 | `Robbery010_x264.mp4` | Robbery | train | train | PRESERVED |
| 191 | `Robbery011_x264.mp4` | Robbery | train | validation | VIOLATION (train -> validation) |
| 192 | `Robbery012_x264.mp4` | Robbery | train | test | VIOLATION (train -> test) |
| 193 | `Robbery013_x264.mp4` | Robbery | train | validation | VIOLATION (train -> validation) |
| 194 | `Robbery014_x264.mp4` | Robbery | train | train | PRESERVED |
| 195 | `Robbery015_x264.mp4` | Robbery | train | validation | VIOLATION (train -> validation) |
| 196 | `Robbery016_x264.mp4` | Robbery | test | test | PRESERVED |
| 197 | `Robbery017_x264.mp4` | Robbery | train | train | PRESERVED |
| 198 | `Robbery018_x264.mp4` | Robbery | test | test | PRESERVED |
| 199 | `Robbery019_x264.mp4` | Robbery | validation | train | VIOLATION (validation -> train) |
| 200 | `Robbery020_x264.mp4` | Robbery | train | train | PRESERVED |
| 201 | `Shooting001_x264.mp4` | Shooting | validation | test | VIOLATION (validation -> test) |
| 202 | `Shooting002_x264.mp4` | Shooting | train | train | PRESERVED |
| 203 | `Shooting003_x264.mp4` | Shooting | validation | test | VIOLATION (validation -> test) |
| 204 | `Shooting004_x264.mp4` | Shooting | test | train | VIOLATION (test -> train) |
| 205 | `Shooting005_x264.mp4` | Shooting | train | train | PRESERVED |
| 206 | `Shooting006_x264.mp4` | Shooting | train | train | PRESERVED |
| 207 | `Shooting007_x264.mp4` | Shooting | train | train | PRESERVED |
| 208 | `Shooting008_x264.mp4` | Shooting | test | train | VIOLATION (test -> train) |
| 209 | `Shooting009_x264.mp4` | Shooting | train | train | PRESERVED |
| 210 | `Shooting010_x264.mp4` | Shooting | train | train | PRESERVED |
| 211 | `Shooting011_x264.mp4` | Shooting | validation | train | VIOLATION (validation -> train) |
| 212 | `Shooting012_x264.mp4` | Shooting | train | train | PRESERVED |
| 213 | `Shooting013_x264.mp4` | Shooting | train | test | VIOLATION (train -> test) |
| 214 | `Shooting014_x264.mp4` | Shooting | train | train | PRESERVED |
| 215 | `Shooting015_x264.mp4` | Shooting | train | train | PRESERVED |
| 216 | `Shooting017_x264.mp4` | Shooting | train | train | PRESERVED |
| 217 | `Shooting018_x264.mp4` | Shooting | train | test | VIOLATION (train -> test) |
| 218 | `Shooting019_x264.mp4` | Shooting | train | validation | VIOLATION (train -> validation) |
| 219 | `Shooting020_x264.mp4` | Shooting | test | train | VIOLATION (test -> train) |
| 220 | `Shooting021_x264.mp4` | Shooting | train | train | PRESERVED |
| 221 | `Shoplifting001_x264.mp4` | Shoplifting | train | test | VIOLATION (train -> test) |
| 222 | `Shoplifting003_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 223 | `Shoplifting004_x264.mp4` | Shoplifting | test | train | VIOLATION (test -> train) |
| 224 | `Shoplifting005_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 225 | `Shoplifting006_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 226 | `Shoplifting007_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 227 | `Shoplifting008_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 228 | `Shoplifting009_x264.mp4` | Shoplifting | validation | train | VIOLATION (validation -> train) |
| 229 | `Shoplifting010_x264.mp4` | Shoplifting | validation | train | VIOLATION (validation -> train) |
| 230 | `Shoplifting012_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 231 | `Shoplifting013_x264.mp4` | Shoplifting | test | train | VIOLATION (test -> train) |
| 232 | `Shoplifting014_x264.mp4` | Shoplifting | train | test | VIOLATION (train -> test) |
| 233 | `Shoplifting015_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 234 | `Shoplifting016_x264.mp4` | Shoplifting | train | validation | VIOLATION (train -> validation) |
| 235 | `Shoplifting017_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 236 | `Shoplifting018_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 237 | `Shoplifting019_x264.mp4` | Shoplifting | test | train | VIOLATION (test -> train) |
| 238 | `Shoplifting020_x264.mp4` | Shoplifting | train | train | PRESERVED |
| 239 | `Shoplifting021_x264.mp4` | Shoplifting | train | validation | VIOLATION (train -> validation) |
| 240 | `Shoplifting022_x264.mp4` | Shoplifting | validation | test | VIOLATION (validation -> test) |
| 241 | `Stealing002_x264.mp4` | Stealing | train | validation | VIOLATION (train -> validation) |
| 242 | `Stealing003_x264.mp4` | Stealing | train | train | PRESERVED |
| 243 | `Stealing004_x264.mp4` | Stealing | train | train | PRESERVED |
| 244 | `Stealing006_x264.mp4` | Stealing | train | train | PRESERVED |
| 245 | `Stealing007_x264.mp4` | Stealing | train | test | VIOLATION (train -> test) |
| 246 | `Stealing008_x264.mp4` | Stealing | train | train | PRESERVED |
| 247 | `Stealing009_x264.mp4` | Stealing | train | validation | VIOLATION (train -> validation) |
| 248 | `Stealing010_x264.mp4` | Stealing | train | train | PRESERVED |
| 249 | `Stealing011_x264.mp4` | Stealing | train | train | PRESERVED |
| 250 | `Stealing012_x264.mp4` | Stealing | train | validation | VIOLATION (train -> validation) |
| 251 | `Stealing013_x264.mp4` | Stealing | train | train | PRESERVED |
| 252 | `Stealing014_x264.mp4` | Stealing | test | train | VIOLATION (test -> train) |
| 253 | `Stealing015_x264.mp4` | Stealing | train | test | VIOLATION (train -> test) |
| 254 | `Stealing016_x264.mp4` | Stealing | test | train | VIOLATION (test -> train) |
| 255 | `Stealing017_x264.mp4` | Stealing | validation | train | VIOLATION (validation -> train) |
| 256 | `Stealing018_x264.mp4` | Stealing | train | validation | VIOLATION (train -> validation) |
| 257 | `Stealing019_x264.mp4` | Stealing | validation | train | VIOLATION (validation -> train) |
| 258 | `Stealing020_x264.mp4` | Stealing | validation | train | VIOLATION (validation -> train) |
| 259 | `Stealing021_x264.mp4` | Stealing | train | train | PRESERVED |
| 260 | `Stealing022_x264.mp4` | Stealing | test | train | VIOLATION (test -> train) |
| 261 | `Vandalism001_x264.mp4` | Vandalism | train | train | PRESERVED |
| 262 | `Vandalism002_x264.mp4` | Vandalism | train | train | PRESERVED |
| 263 | `Vandalism003_x264.mp4` | Vandalism | train | train | PRESERVED |
| 264 | `Vandalism004_x264.mp4` | Vandalism | train | train | PRESERVED |
| 265 | `Vandalism005_x264.mp4` | Vandalism | test | test | PRESERVED |
| 266 | `Vandalism006_x264.mp4` | Vandalism | validation | validation | PRESERVED |
| 267 | `Vandalism007_x264.mp4` | Vandalism | train | train | PRESERVED |
| 268 | `Vandalism008_x264.mp4` | Vandalism | train | train | PRESERVED |
| 269 | `Vandalism009_x264.mp4` | Vandalism | train | validation | VIOLATION (train -> validation) |
| 270 | `Vandalism010_x264.mp4` | Vandalism | train | validation | VIOLATION (train -> validation) |
| 271 | `Vandalism011_x264.mp4` | Vandalism | train | train | PRESERVED |
| 272 | `Vandalism012_x264.mp4` | Vandalism | train | train | PRESERVED |
| 273 | `Vandalism013_x264.mp4` | Vandalism | train | train | PRESERVED |
| 274 | `Vandalism014_x264.mp4` | Vandalism | validation | train | VIOLATION (validation -> train) |
| 275 | `Vandalism015_x264.mp4` | Vandalism | test | validation | VIOLATION (test -> validation) |
| 276 | `Vandalism016_x264.mp4` | Vandalism | train | test | VIOLATION (train -> test) |
| 277 | `Vandalism017_x264.mp4` | Vandalism | train | train | PRESERVED |
| 278 | `Vandalism018_x264.mp4` | Vandalism | test | test | PRESERVED |
| 279 | `Vandalism019_x264.mp4` | Vandalism | train | test | VIOLATION (train -> test) |
| 280 | `Vandalism020_x264.mp4` | Vandalism | validation | train | VIOLATION (validation -> train) |

---

## 6. Expanded Video IDs and Assignments (All 374 Videos)

| # | Video Filename | Class | Official UCF-Crime Origin | Current Split | Intended Split | Compliance |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | `Abuse021_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 2 | `Abuse022_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 3 | `Abuse023_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 4 | `Abuse024_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 5 | `Abuse025_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 6 | `Abuse026_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 7 | `Abuse027_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 8 | `Abuse029_x264.mp4` | Abuse | Anomaly_Train | validation | train | MISPLACED (validation) |
| 9 | `Abuse031_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 10 | `Abuse032_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 11 | `Abuse033_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 12 | `Abuse034_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 13 | `Abuse035_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 14 | `Abuse036_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 15 | `Abuse037_x264.mp4` | Abuse | Anomaly_Train | validation | train | MISPLACED (validation) |
| 16 | `Abuse038_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 17 | `Abuse039_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 18 | `Abuse040_x264.mp4` | Abuse | Anomaly_Train | validation | train | MISPLACED (validation) |
| 19 | `Abuse041_x264.mp4` | Abuse | Anomaly_Train | validation | train | MISPLACED (validation) |
| 20 | `Abuse042_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 21 | `Abuse043_x264.mp4` | Abuse | Anomaly_Train | test | train | MISPLACED (test) |
| 22 | `Abuse044_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 23 | `Abuse045_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 24 | `Abuse046_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 25 | `Abuse047_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 26 | `Abuse048_x264.mp4` | Abuse | Anomaly_Train | validation | train | MISPLACED (validation) |
| 27 | `Abuse049_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 28 | `Abuse050_x264.mp4` | Abuse | Anomaly_Train | train | train | Compliant |
| 29 | `Arrest021_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 30 | `Arrest022_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 31 | `Arrest023_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 32 | `Arrest025_x264.mp4` | Arrest | Anomaly_Train | validation | train | MISPLACED (validation) |
| 33 | `Arrest026_x264.mp4` | Arrest | Anomaly_Train | test | train | MISPLACED (test) |
| 34 | `Arrest027_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 35 | `Arrest028_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 36 | `Arrest029_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 37 | `Arrest031_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 38 | `Arrest032_x264.mp4` | Arrest | Anomaly_Train | test | train | MISPLACED (test) |
| 39 | `Arrest033_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 40 | `Arrest034_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 41 | `Arrest035_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 42 | `Arrest036_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 43 | `Arrest037_x264.mp4` | Arrest | Anomaly_Train | test | train | MISPLACED (test) |
| 44 | `Arrest038_x264.mp4` | Arrest | Anomaly_Train | test | train | MISPLACED (test) |
| 45 | `Arrest040_x264.mp4` | Arrest | Anomaly_Train | validation | train | MISPLACED (validation) |
| 46 | `Arrest041_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 47 | `Arrest042_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 48 | `Arrest043_x264.mp4` | Arrest | Anomaly_Train | validation | train | MISPLACED (validation) |
| 49 | `Arrest044_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 50 | `Arrest046_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 51 | `Arrest047_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 52 | `Arrest048_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 53 | `Arrest049_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 54 | `Arrest050_x264.mp4` | Arrest | Anomaly_Train | train | train | Compliant |
| 55 | `Arrest051_x264.mp4` | Arrest | Anomaly_Train | validation | train | MISPLACED (validation) |
| 56 | `Arson023_x264.mp4` | Arson | Anomaly_Train | test | train | MISPLACED (test) |
| 57 | `Arson024_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 58 | `Arson025_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 59 | `Arson026_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 60 | `Arson027_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 61 | `Arson028_x264.mp4` | Arson | Anomaly_Train | test | train | MISPLACED (test) |
| 62 | `Arson029_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 63 | `Arson030_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 64 | `Arson031_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 65 | `Arson032_x264.mp4` | Arson | Anomaly_Train | validation | train | MISPLACED (validation) |
| 66 | `Arson034_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 67 | `Arson036_x264.mp4` | Arson | Anomaly_Train | test | train | MISPLACED (test) |
| 68 | `Arson037_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 69 | `Arson038_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 70 | `Arson039_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 71 | `Arson040_x264.mp4` | Arson | Anomaly_Train | validation | train | MISPLACED (validation) |
| 72 | `Arson042_x264.mp4` | Arson | Anomaly_Train | test | train | MISPLACED (test) |
| 73 | `Arson044_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 74 | `Arson045_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 75 | `Arson046_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 76 | `Arson047_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 77 | `Arson048_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 78 | `Arson049_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 79 | `Arson050_x264.mp4` | Arson | Anomaly_Train | test | train | MISPLACED (test) |
| 80 | `Arson051_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 81 | `Arson052_x264.mp4` | Arson | Anomaly_Train | train | train | Compliant |
| 82 | `Arson053_x264.mp4` | Arson | Anomaly_Train | validation | train | MISPLACED (validation) |
| 83 | `Assault022_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 84 | `Assault023_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 85 | `Assault024_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 86 | `Assault025_x264.mp4` | Assault | Anomaly_Train | validation | train | MISPLACED (validation) |
| 87 | `Assault026_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 88 | `Assault027_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 89 | `Assault028_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 90 | `Assault029_x264.mp4` | Assault | Anomaly_Train | test | train | MISPLACED (test) |
| 91 | `Assault030_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 92 | `Assault031_x264.mp4` | Assault | Anomaly_Train | test | train | MISPLACED (test) |
| 93 | `Assault032_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 94 | `Assault033_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 95 | `Assault034_x264.mp4` | Assault | Anomaly_Train | test | train | MISPLACED (test) |
| 96 | `Assault035_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 97 | `Assault036_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 98 | `Assault037_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 99 | `Assault038_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 100 | `Assault039_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 101 | `Assault040_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 102 | `Assault041_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 103 | `Assault042_x264.mp4` | Assault | Anomaly_Train | validation | train | MISPLACED (validation) |
| 104 | `Assault044_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 105 | `Assault045_x264.mp4` | Assault | Anomaly_Train | validation | train | MISPLACED (validation) |
| 106 | `Assault046_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 107 | `Assault047_x264.mp4` | Assault | Anomaly_Train | test | train | MISPLACED (test) |
| 108 | `Assault048_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 109 | `Assault049_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 110 | `Assault050_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 111 | `Assault051_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 112 | `Assault052_x264.mp4` | Assault | Anomaly_Train | train | train | Compliant |
| 113 | `Burglary022_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 114 | `Burglary023_x264.mp4` | Burglary | Anomaly_Train | test | train | MISPLACED (test) |
| 115 | `Burglary025_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 116 | `Burglary026_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 117 | `Burglary027_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 118 | `Burglary028_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 119 | `Burglary029_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 120 | `Burglary030_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 121 | `Burglary031_x264.mp4` | Burglary | Anomaly_Train | test | train | MISPLACED (test) |
| 122 | `Burglary034_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 123 | `Burglary036_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 124 | `Burglary038_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 125 | `Burglary039_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 126 | `Burglary040_x264.mp4` | Burglary | Anomaly_Train | test | train | MISPLACED (test) |
| 127 | `Burglary041_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 128 | `Burglary042_x264.mp4` | Burglary | Anomaly_Train | validation | train | MISPLACED (validation) |
| 129 | `Burglary043_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 130 | `Burglary044_x264.mp4` | Burglary | Anomaly_Train | validation | train | MISPLACED (validation) |
| 131 | `Burglary045_x264.mp4` | Burglary | Anomaly_Train | validation | train | MISPLACED (validation) |
| 132 | `Burglary046_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 133 | `Burglary047_x264.mp4` | Burglary | Anomaly_Train | validation | train | MISPLACED (validation) |
| 134 | `Burglary048_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 135 | `Burglary049_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 136 | `Burglary050_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 137 | `Burglary051_x264.mp4` | Burglary | Anomaly_Train | validation | train | MISPLACED (validation) |
| 138 | `Burglary052_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 139 | `Burglary053_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 140 | `Burglary054_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 141 | `Burglary055_x264.mp4` | Burglary | Anomaly_Train | train | train | Compliant |
| 142 | `Burglary056_x264.mp4` | Burglary | Anomaly_Train | test | train | MISPLACED (test) |
| 143 | `Explosion023_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 144 | `Explosion024_x264.mp4` | Explosion | Anomaly_Train | test | train | MISPLACED (test) |
| 145 | `Explosion026_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 146 | `Explosion030_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 147 | `Explosion032_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 148 | `Explosion034_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 149 | `Explosion037_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 150 | `Explosion038_x264.mp4` | Explosion | Anomaly_Train | validation | train | MISPLACED (validation) |
| 151 | `Explosion040_x264.mp4` | Explosion | Anomaly_Train | test | train | MISPLACED (test) |
| 152 | `Explosion041_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 153 | `Explosion042_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 154 | `Explosion044_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 155 | `Explosion045_x264.mp4` | Explosion | Anomaly_Train | validation | train | MISPLACED (validation) |
| 156 | `Explosion046_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 157 | `Explosion047_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 158 | `Explosion048_x264.mp4` | Explosion | Anomaly_Train | test | train | MISPLACED (test) |
| 159 | `Explosion050_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 160 | `Explosion051_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 161 | `Explosion052_x264.mp4` | Explosion | Anomaly_Train | train | train | Compliant |
| 162 | `Fighting022_x264.mp4` | Fighting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 163 | `Fighting023_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 164 | `Fighting024_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 165 | `Fighting025_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 166 | `Fighting026_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 167 | `Fighting027_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 168 | `Fighting028_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 169 | `Fighting029_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 170 | `Fighting030_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 171 | `Fighting031_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 172 | `Fighting032_x264.mp4` | Fighting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 173 | `Fighting034_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 174 | `Fighting035_x264.mp4` | Fighting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 175 | `Fighting036_x264.mp4` | Fighting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 176 | `Fighting037_x264.mp4` | Fighting | Anomaly_Train | test | train | MISPLACED (test) |
| 177 | `Fighting038_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 178 | `Fighting039_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 179 | `Fighting040_x264.mp4` | Fighting | Anomaly_Train | test | train | MISPLACED (test) |
| 180 | `Fighting041_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 181 | `Fighting043_x264.mp4` | Fighting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 182 | `Fighting044_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 183 | `Fighting045_x264.mp4` | Fighting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 184 | `Fighting046_x264.mp4` | Fighting | Anomaly_Train | test | train | MISPLACED (test) |
| 185 | `Fighting048_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 186 | `Fighting049_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 187 | `Fighting050_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 188 | `Fighting051_x264.mp4` | Fighting | Anomaly_Train | train | train | Compliant |
| 189 | `Normal_Videos031_x264.mp4` | NormalVideos | Anomaly_Train | test | train | MISPLACED (test) |
| 190 | `Normal_Videos032_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 191 | `Normal_Videos035_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 192 | `Normal_Videos036_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 193 | `Normal_Videos037_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 194 | `Normal_Videos038_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 195 | `Normal_Videos039_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 196 | `Normal_Videos040_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 197 | `Normal_Videos043_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 198 | `Normal_Videos044_x264.mp4` | NormalVideos | Anomaly_Train | test | train | MISPLACED (test) |
| 199 | `Normal_Videos045_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 200 | `Normal_Videos046_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 201 | `Normal_Videos047_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 202 | `Normal_Videos049_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 203 | `Normal_Videos052_x264.mp4` | NormalVideos | Anomaly_Train | validation | train | MISPLACED (validation) |
| 204 | `Normal_Videos053_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 205 | `Normal_Videos054_x264.mp4` | NormalVideos | Anomaly_Train | validation | train | MISPLACED (validation) |
| 206 | `Normal_Videos055_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 207 | `Normal_Videos057_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 208 | `Normal_Videos058_x264.mp4` | NormalVideos | Anomaly_Train | validation | train | MISPLACED (validation) |
| 209 | `Normal_Videos060_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 210 | `Normal_Videos061_x264.mp4` | NormalVideos | Anomaly_Train | test | train | MISPLACED (test) |
| 211 | `Normal_Videos062_x264.mp4` | NormalVideos | Anomaly_Train | test | train | MISPLACED (test) |
| 212 | `Normal_Videos064_x264.mp4` | NormalVideos | Anomaly_Train | validation | train | MISPLACED (validation) |
| 213 | `Normal_Videos065_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 214 | `Normal_Videos066_x264.mp4` | NormalVideos | Anomaly_Train | validation | train | MISPLACED (validation) |
| 215 | `Normal_Videos068_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 216 | `Normal_Videos069_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 217 | `Normal_Videos071_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 218 | `Normal_Videos072_x264.mp4` | NormalVideos | Anomaly_Train | train | train | Compliant |
| 219 | `RoadAccidents023_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 220 | `RoadAccidents024_x264.mp4` | RoadAccidents | Anomaly_Train | validation | train | MISPLACED (validation) |
| 221 | `RoadAccidents025_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 222 | `RoadAccidents026_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 223 | `RoadAccidents027_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 224 | `RoadAccidents028_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 225 | `RoadAccidents029_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 226 | `RoadAccidents030_x264.mp4` | RoadAccidents | Anomaly_Train | test | train | MISPLACED (test) |
| 227 | `RoadAccidents031_x264.mp4` | RoadAccidents | Anomaly_Train | validation | train | MISPLACED (validation) |
| 228 | `RoadAccidents032_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 229 | `RoadAccidents033_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 230 | `RoadAccidents034_x264.mp4` | RoadAccidents | Anomaly_Train | test | train | MISPLACED (test) |
| 231 | `RoadAccidents035_x264.mp4` | RoadAccidents | Anomaly_Train | test | train | MISPLACED (test) |
| 232 | `RoadAccidents036_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 233 | `RoadAccidents037_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 234 | `RoadAccidents038_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 235 | `RoadAccidents039_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 236 | `RoadAccidents040_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 237 | `RoadAccidents041_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 238 | `RoadAccidents042_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 239 | `RoadAccidents043_x264.mp4` | RoadAccidents | Anomaly_Train | test | train | MISPLACED (test) |
| 240 | `RoadAccidents044_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 241 | `RoadAccidents046_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 242 | `RoadAccidents047_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 243 | `RoadAccidents048_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 244 | `RoadAccidents049_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 245 | `RoadAccidents050_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 246 | `RoadAccidents051_x264.mp4` | RoadAccidents | Anomaly_Train | validation | train | MISPLACED (validation) |
| 247 | `RoadAccidents052_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 248 | `RoadAccidents053_x264.mp4` | RoadAccidents | Anomaly_Train | train | train | Compliant |
| 249 | `Robbery021_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 250 | `Robbery022_x264.mp4` | Robbery | Anomaly_Train | test | train | MISPLACED (test) |
| 251 | `Robbery023_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 252 | `Robbery024_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 253 | `Robbery025_x264.mp4` | Robbery | Anomaly_Train | validation | train | MISPLACED (validation) |
| 254 | `Robbery026_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 255 | `Robbery027_x264.mp4` | Robbery | Anomaly_Train | test | train | MISPLACED (test) |
| 256 | `Robbery028_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 257 | `Robbery029_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 258 | `Robbery030_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 259 | `Robbery031_x264.mp4` | Robbery | Anomaly_Train | validation | train | MISPLACED (validation) |
| 260 | `Robbery032_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 261 | `Robbery033_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 262 | `Robbery034_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 263 | `Robbery035_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 264 | `Robbery036_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 265 | `Robbery037_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 266 | `Robbery038_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 267 | `Robbery039_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 268 | `Robbery040_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 269 | `Robbery041_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 270 | `Robbery042_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 271 | `Robbery043_x264.mp4` | Robbery | Anomaly_Train | test | train | MISPLACED (test) |
| 272 | `Robbery044_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 273 | `Robbery045_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 274 | `Robbery046_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 275 | `Robbery047_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 276 | `Robbery049_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 277 | `Robbery051_x264.mp4` | Robbery | Anomaly_Train | train | train | Compliant |
| 278 | `Robbery052_x264.mp4` | Robbery | Anomaly_Train | test | train | MISPLACED (test) |
| 279 | `Shooting023_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 280 | `Shooting025_x264.mp4` | Shooting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 281 | `Shooting027_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 282 | `Shooting029_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 283 | `Shooting030_x264.mp4` | Shooting | Anomaly_Train | test | train | MISPLACED (test) |
| 284 | `Shooting031_x264.mp4` | Shooting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 285 | `Shooting036_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 286 | `Shooting038_x264.mp4` | Shooting | Anomaly_Train | test | train | MISPLACED (test) |
| 287 | `Shooting039_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 288 | `Shooting040_x264.mp4` | Shooting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 289 | `Shooting041_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 290 | `Shooting042_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 291 | `Shooting044_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 292 | `Shooting050_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 293 | `Shooting051_x264.mp4` | Shooting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 294 | `Shooting052_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 295 | `Shooting053_x264.mp4` | Shooting | Anomaly_Train | test | train | MISPLACED (test) |
| 296 | `Shooting054_x264.mp4` | Shooting | Anomaly_Train | train | train | Compliant |
| 297 | `Shoplifting024_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 298 | `Shoplifting025_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 299 | `Shoplifting026_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 300 | `Shoplifting030_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 301 | `Shoplifting032_x264.mp4` | Shoplifting | Anomaly_Train | test | train | MISPLACED (test) |
| 302 | `Shoplifting036_x264.mp4` | Shoplifting | Anomaly_Train | test | train | MISPLACED (test) |
| 303 | `Shoplifting038_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 304 | `Shoplifting040_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 305 | `Shoplifting041_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 306 | `Shoplifting042_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 307 | `Shoplifting043_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 308 | `Shoplifting045_x264.mp4` | Shoplifting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 309 | `Shoplifting047_x264.mp4` | Shoplifting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 310 | `Shoplifting048_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 311 | `Shoplifting050_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 312 | `Shoplifting051_x264.mp4` | Shoplifting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 313 | `Shoplifting052_x264.mp4` | Shoplifting | Anomaly_Train | test | train | MISPLACED (test) |
| 314 | `Shoplifting053_x264.mp4` | Shoplifting | Anomaly_Train | validation | train | MISPLACED (validation) |
| 315 | `Shoplifting054_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 316 | `Shoplifting055_x264.mp4` | Shoplifting | Anomaly_Train | train | train | Compliant |
| 317 | `Stealing023_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 318 | `Stealing024_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 319 | `Stealing025_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 320 | `Stealing026_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 321 | `Stealing027_x264.mp4` | Stealing | Anomaly_Train | validation | train | MISPLACED (validation) |
| 322 | `Stealing028_x264.mp4` | Stealing | Anomaly_Train | validation | train | MISPLACED (validation) |
| 323 | `Stealing029_x264.mp4` | Stealing | Anomaly_Train | test | train | MISPLACED (test) |
| 324 | `Stealing030_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 325 | `Stealing031_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 326 | `Stealing032_x264.mp4` | Stealing | Anomaly_Train | test | train | MISPLACED (test) |
| 327 | `Stealing035_x264.mp4` | Stealing | Anomaly_Train | test | train | MISPLACED (test) |
| 328 | `Stealing037_x264.mp4` | Stealing | Anomaly_Train | validation | train | MISPLACED (validation) |
| 329 | `Stealing042_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 330 | `Stealing043_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 331 | `Stealing044_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 332 | `Stealing045_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 333 | `Stealing046_x264.mp4` | Stealing | Anomaly_Train | test | train | MISPLACED (test) |
| 334 | `Stealing047_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 335 | `Stealing048_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 336 | `Stealing049_x264.mp4` | Stealing | Anomaly_Train | test | train | MISPLACED (test) |
| 337 | `Stealing050_x264.mp4` | Stealing | Anomaly_Train | test | train | MISPLACED (test) |
| 338 | `Stealing051_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 339 | `Stealing052_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 340 | `Stealing053_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 341 | `Stealing054_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 342 | `Stealing055_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 343 | `Stealing057_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 344 | `Stealing059_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 345 | `Stealing060_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 346 | `Stealing061_x264.mp4` | Stealing | Anomaly_Train | train | train | Compliant |
| 347 | `Vandalism021_x264.mp4` | Vandalism | Anomaly_Train | test | train | MISPLACED (test) |
| 348 | `Vandalism022_x264.mp4` | Vandalism | Anomaly_Train | test | train | MISPLACED (test) |
| 349 | `Vandalism023_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 350 | `Vandalism024_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 351 | `Vandalism025_x264.mp4` | Vandalism | Anomaly_Train | validation | train | MISPLACED (validation) |
| 352 | `Vandalism026_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 353 | `Vandalism027_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 354 | `Vandalism029_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 355 | `Vandalism030_x264.mp4` | Vandalism | Anomaly_Train | test | train | MISPLACED (test) |
| 356 | `Vandalism031_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 357 | `Vandalism032_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 358 | `Vandalism033_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 359 | `Vandalism034_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 360 | `Vandalism035_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 361 | `Vandalism037_x264.mp4` | Vandalism | Anomaly_Train | validation | train | MISPLACED (validation) |
| 362 | `Vandalism038_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 363 | `Vandalism039_x264.mp4` | Vandalism | Anomaly_Train | validation | train | MISPLACED (validation) |
| 364 | `Vandalism040_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 365 | `Vandalism041_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 366 | `Vandalism042_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 367 | `Vandalism043_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 368 | `Vandalism044_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 369 | `Vandalism045_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 370 | `Vandalism046_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 371 | `Vandalism047_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 372 | `Vandalism048_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 373 | `Vandalism049_x264.mp4` | Vandalism | Anomaly_Train | train | train | Compliant |
| 374 | `Vandalism050_x264.mp4` | Vandalism | Anomaly_Train | test | train | MISPLACED (test) |

---

## 7. Recommended Remediation Plan

To achieve the user-intended split architecture (**569 Train / 42 Val / 43 Test**) without corrupting benchmark integrity:
1. **Do NOT train models** on the current dataset.
2. **Lock Baseline Splits**: Use the exact split mapping from `temporal_gru_v1/manifest.json`:
   - 195 Baseline Training videos -> `train/`
   - 42 Baseline Validation videos -> `validation/`
   - 43 Baseline Testing videos -> `test/`
3. **Direct All Expanded Videos to Training**: Direct all 374 newly downloaded `Anomaly_Train` videos exclusively into `train/`.
4. **Regenerate the Dataset**: Run a corrected preparation script that maintains these explicit assignments.
