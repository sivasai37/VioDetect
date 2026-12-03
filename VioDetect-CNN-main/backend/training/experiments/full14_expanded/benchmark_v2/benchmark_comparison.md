# VioDetect-CNN: Controlled Model Benchmark Evaluation Report

> **Evaluation Date**: 2026-11-02  
> **Evaluated Models**: Production Baseline (`best_cnn_model.h5`) vs. V2 Candidate (`best_cnn_model_v2.h5`)  
> **Held-Out Test Partition**: `backend/training/experiments/full14_expanded/dataset_v2/test/` (43 Videos / 430 Frames)  
> **Inference Protocol**: ResNet50 Preprocessing + Top-3 Frame Probability Aggregation + NormalVideos Override (0.35)  

---

## Important Benchmark Limitation & Disclosure

> [!IMPORTANT]
> **Test Partition Context & Limitation Disclosure**:
> The 43-video test set evaluated in this benchmark represents the pre-established baseline held-out split (3 videos for each of the 13 violence classes, and 4 videos for NormalVideos).
> Because this exact 43-video subset was partitioned as the held-out set during earlier project development, **these benchmark numbers must NOT be interpreted as an independent final generalization estimate across unseen external domains**.
> Rather, this is a **rigorously controlled internal head-to-head comparison** that isolates the precise empirical effect of augmenting the training library with 374 official `Anomaly_Train` videos.

---

## 1. Executive Side-by-Side Summary

| Metric | Production Model | V2 Candidate Model | Absolute Delta (V2 - Prod) | Relative Change |
| :--- | :---: | :---: | :---: | :---: |
| **Video Accuracy** | **60.47%** (26/43) | **65.12%** (28/43) | **+4.65%** | +7.69% |
| **Macro Precision** | **61.51%** | **64.17%** | **+2.66%** | +4.32% |
| **Macro Recall** | **60.71%** | **64.88%** | **+4.17%** | +6.87% |
| **Macro F1-Score** | **58.66%** | **60.53%** | **+1.87%** | +3.19% |
| **Weighted F1-Score** | **58.46%** | **60.67%** | **+2.21%** | +3.78% |
| **Avg Latency / Video** | **862.0 ms** | **983.2 ms** | **+121.2 ms** | - |

---

## 2. Per-Class Performance Comparison

| Class Name | Support | Prod Prec | Prod Rec | Prod F1 | V2 Prec | V2 Rec | V2 F1 | Delta F1 (V2 - Prod) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Abuse** | 3 | 100.0% | 100.0% | 100.0% | 75.0% | 100.0% | 85.7% | **-14.3%** | 🔴 Worsened |
| **Arrest** | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | **+0.0%** | ⚪ Unchanged |
| **Arson** | 3 | 42.9% | 100.0% | 60.0% | 50.0% | 100.0% | 66.7% | **+6.7%** | 🟢 Improved |
| **Assault** | 3 | 75.0% | 100.0% | 85.7% | 60.0% | 100.0% | 75.0% | **-10.7%** | 🔴 Worsened |
| **Burglary** | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | **+0.0%** | ⚪ Unchanged |
| **Explosion** | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **+0.0%** | ⚪ Unchanged |
| **Fighting** | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | **+0.0%** | ⚪ Unchanged |
| **NormalVideos** | 4 | 50.0% | 50.0% | 50.0% | 60.0% | 75.0% | 66.7% | **+16.7%** | 🟢 Improved |
| **RoadAccidents** | 3 | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | 33.3% | **+0.0%** | ⚪ Unchanged |
| **Robbery** | 3 | 50.0% | 66.7% | 57.1% | 60.0% | 100.0% | 75.0% | **+17.9%** | 🟢 Improved |
| **Shooting** | 3 | 50.0% | 33.3% | 40.0% | 100.0% | 33.3% | 50.0% | **+10.0%** | 🟢 Improved |
| **Shoplifting** | 3 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **+0.0%** | ⚪ Unchanged |
| **Stealing** | 3 | 60.0% | 100.0% | 75.0% | 60.0% | 100.0% | 75.0% | **+0.0%** | ⚪ Unchanged |
| **Vandalism** | 3 | 100.0% | 66.7% | 80.0% | 100.0% | 66.7% | 80.0% | **+0.0%** | ⚪ Unchanged |

---

## 3. Class-Level Diagnostic Analysis

### Improved Classes:
- **Robbery**: F1 improved by **+17.86%**
- **NormalVideos**: F1 improved by **+16.67%**
- **Shooting**: F1 improved by **+10.00%**
- **Arson**: F1 improved by **+6.67%**

### Worsened Classes:
- **Abuse**: F1 decreased by **-14.29%**
- **Assault**: F1 decreased by **-10.71%**

### Frequently Confused Pairs:
**Production Confusions:**
- `Arrest` mistakenly classified as `Arson`
- `Burglary` mistakenly classified as `Stealing`
- `Explosion` mistakenly classified as `Arson`
- `Explosion` mistakenly classified as `NormalVideos`
- `Explosion` mistakenly classified as `NormalVideos`
- `Fighting` mistakenly classified as `Arson`
- `NormalVideos` mistakenly classified as `RoadAccidents`
- `NormalVideos` mistakenly classified as `Shoplifting`
- `RoadAccidents` mistakenly classified as `Explosion`
- `RoadAccidents` mistakenly classified as `Shooting`
- `Robbery` mistakenly classified as `Shoplifting`
- `Shooting` mistakenly classified as `Assault`
- `Shooting` mistakenly classified as `RoadAccidents`
- `Shoplifting` mistakenly classified as `Arson`
- `Shoplifting` mistakenly classified as `Robbery`
- `Shoplifting` mistakenly classified as `Robbery`
- `Vandalism` mistakenly classified as `Stealing`

**V2 Candidate Confusions:**
- `Arrest` mistakenly classified as `Arson`
- `Burglary` mistakenly classified as `Stealing`
- `Explosion` mistakenly classified as `Arson`
- `Explosion` mistakenly classified as `NormalVideos`
- `Explosion` mistakenly classified as `NormalVideos`
- `Fighting` mistakenly classified as `Abuse`
- `NormalVideos` mistakenly classified as `RoadAccidents`
- `RoadAccidents` mistakenly classified as `Assault`
- `RoadAccidents` mistakenly classified as `Explosion`
- `Shooting` mistakenly classified as `Assault`
- `Shooting` mistakenly classified as `RoadAccidents`
- `Shoplifting` mistakenly classified as `Arson`
- `Shoplifting` mistakenly classified as `Robbery`
- `Shoplifting` mistakenly classified as `Robbery`
- `Vandalism` mistakenly classified as `Stealing`

---

## 4. Head-to-Head Video Predictions

| Video Name | True Class | Production Prediction (Conf) | V2 Prediction (Conf) | Outcome |
| :--- | :--- | :--- | :--- | :--- |
| `Abuse001_x264` | **Abuse** | Abuse (49.2%) | Abuse (49.2%) | ✅ Both Correct |
| `Abuse004_x264` | **Abuse** | Abuse (65.2%) | Abuse (50.4%) | ✅ Both Correct |
| `Abuse009_x264` | **Abuse** | Abuse (60.2%) | Abuse (65.7%) | ✅ Both Correct |
| `Arrest007_x264` | **Arrest** | Arson (27.7%) | Arson (25.2%) | ❌ Both Incorrect |
| `Arrest018_x264` | **Arrest** | Arrest (90.1%) | Arrest (83.2%) | ✅ Both Correct |
| `Arrest020_x264` | **Arrest** | Arrest (44.7%) | Arrest (43.5%) | ✅ Both Correct |
| `Arson005_x264` | **Arson** | Arson (59.6%) | Arson (59.6%) | ✅ Both Correct |
| `Arson013_x264` | **Arson** | Arson (41.1%) | Arson (43.4%) | ✅ Both Correct |
| `Arson020_x264` | **Arson** | Arson (53.9%) | Arson (48.8%) | ✅ Both Correct |
| `Assault002_x264` | **Assault** | Assault (71.0%) | Assault (74.9%) | ✅ Both Correct |
| `Assault003_x264` | **Assault** | Assault (56.8%) | Assault (60.4%) | ✅ Both Correct |
| `Assault008_x264` | **Assault** | Assault (60.0%) | Assault (45.7%) | ✅ Both Correct |
| `Burglary006_x264` | **Burglary** | Burglary (93.1%) | Burglary (98.2%) | ✅ Both Correct |
| `Burglary018_x264` | **Burglary** | Stealing (49.7%) | Stealing (89.6%) | ❌ Both Incorrect |
| `Burglary020_x264` | **Burglary** | Burglary (56.8%) | Burglary (47.1%) | ✅ Both Correct |
| `Explosion007_x264` | **Explosion** | Arson (64.3%) | Arson (55.8%) | ❌ Both Incorrect |
| `Explosion011_x264` | **Explosion** | NormalVideos (47.5%) | NormalVideos (51.9%) | ❌ Both Incorrect |
| `Explosion019_x264` | **Explosion** | NormalVideos (38.4%) | NormalVideos (41.7%) | ❌ Both Incorrect |
| `Fighting006_x264` | **Fighting** | Fighting (36.9%) | Fighting (47.1%) | ✅ Both Correct |
| `Fighting017_x264` | **Fighting** | Fighting (47.0%) | Fighting (57.1%) | ✅ Both Correct |
| `Fighting018_x264` | **Fighting** | Arson (22.4%) | Abuse (32.6%) | ❌ Both Incorrect |
| `Normal_Videos004_x264` | **NormalVideos** | NormalVideos (83.5%) | NormalVideos (89.2%) | ✅ Both Correct |
| `Normal_Videos011_x264` | **NormalVideos** | NormalVideos (52.7%) | NormalVideos (65.5%) | ✅ Both Correct |
| `Normal_Videos013_x264` | **NormalVideos** | RoadAccidents (27.0%) | RoadAccidents (31.0%) | ❌ Both Incorrect |
| `Normal_Videos026_x264` | **NormalVideos** | Shoplifting (46.0%) | NormalVideos (48.5%) | 🟢 **V2 Fixed** |
| `RoadAccidents006_x264` | **RoadAccidents** | Explosion (44.9%) | Explosion (52.7%) | ❌ Both Incorrect |
| `RoadAccidents017_x264` | **RoadAccidents** | Shooting (40.6%) | Assault (39.8%) | ❌ Both Incorrect |
| `RoadAccidents018_x264` | **RoadAccidents** | RoadAccidents (75.7%) | RoadAccidents (76.0%) | ✅ Both Correct |
| `Robbery005_x264` | **Robbery** | Robbery (33.1%) | Robbery (27.7%) | ✅ Both Correct |
| `Robbery016_x264` | **Robbery** | Shoplifting (36.8%) | Robbery (49.9%) | 🟢 **V2 Fixed** |
| `Robbery018_x264` | **Robbery** | Robbery (61.9%) | Robbery (64.2%) | ✅ Both Correct |
| `Shooting004_x264` | **Shooting** | RoadAccidents (24.1%) | RoadAccidents (25.6%) | ❌ Both Incorrect |
| `Shooting008_x264` | **Shooting** | Assault (51.5%) | Assault (29.5%) | ❌ Both Incorrect |
| `Shooting020_x264` | **Shooting** | Shooting (42.4%) | Shooting (44.0%) | ✅ Both Correct |
| `Shoplifting004_x264` | **Shoplifting** | Robbery (43.1%) | Robbery (66.4%) | ❌ Both Incorrect |
| `Shoplifting013_x264` | **Shoplifting** | Robbery (35.8%) | Robbery (38.7%) | ❌ Both Incorrect |
| `Shoplifting019_x264` | **Shoplifting** | Arson (29.7%) | Arson (29.2%) | ❌ Both Incorrect |
| `Stealing014_x264` | **Stealing** | Stealing (74.9%) | Stealing (80.0%) | ✅ Both Correct |
| `Stealing016_x264` | **Stealing** | Stealing (97.5%) | Stealing (98.7%) | ✅ Both Correct |
| `Stealing022_x264` | **Stealing** | Stealing (87.4%) | Stealing (94.7%) | ✅ Both Correct |
| `Vandalism005_x264` | **Vandalism** | Vandalism (90.7%) | Vandalism (83.9%) | ✅ Both Correct |
| `Vandalism015_x264` | **Vandalism** | Stealing (17.3%) | Stealing (25.0%) | ❌ Both Incorrect |
| `Vandalism018_x264` | **Vandalism** | Vandalism (68.2%) | Vandalism (78.7%) | ✅ Both Correct |

---

## 5. Summary Verdict: Does V2 Genuinely Outperform Production?

**Verdict: YES, V2 OUTPERFORMS PRODUCTION.**  
The V2 candidate model demonstrates higher video-level accuracy (65.12% vs. 60.47%) and improved F1-score across the held-out test corpus.
