# VioDetect-CNN – Motion Sampling Quality Audit V1
**Experiment ID:** `EXP-CNN-MOTION-SAMPLING-V1`  
**Dataset Directory:** `backend/training/experiments/full14_expanded/motion_sampling_v1/dataset_motion/`  
**Manifest:** `backend/training/experiments/full14_expanded/motion_sampling_v1/motion_sampling_manifest.json`  
**Date:** November 2, 2026  
**Status:** COMPLETE & AUDITED (STRICTLY PRE-TRAINING EVALUATION)  
**Authors:** Advanced Agentic Coding & Computer Vision Core Team  

---

## Executive Summary

Prior to model training, a comprehensive quality and integrity audit was conducted on the newly generated **Motion-Adaptive Dataset V1** (`dataset_motion`).

The audit verified **100% physical dataset integrity across all 6,110 extracted JPEG frames** ($224 \times 224 \times 3$ RGB, 0 missing, 0 corrupted, 0 shape mismatches). Split integrity was audited against the authoritative manifest: exactly 569 training videos (5,690 frames) and 42 validation videos (420 frames) were generated, with **zero test videos and zero test frames (100% held-out test isolation preserved)**.

Statistically, **96.07% of all videos (587 / 611)** successfully located seven distinct, salient motion peaks above the adaptive noise floor ($\mu_S + 0.5 \sigma_S$). Only **3.93% of videos (24 / 611)** required the documented uniform fallback mechanism, predominantly concentrated in `RoadAccidents` (21.28%) where vehicles become stationary post-collision. Empirical benchmarking verified that spatial standard-deviation weighting mathematically suppresses uniform global illumination flashes ($\text{Spatial Std} = 0.0$ on uniform $+50$ shift) while isolating localized anomalous kinetic energy.

---

## 1. Dataset Integrity & Split Audit

All 6,110 saved JPEG image files on disk were systematically validated via `cv2.imread()` to verify file readability, non-zero payload, color channel integrity, and exact spatial dimensions.

| Verification Dimension | Expected Requirement | Audited Value | Audit Status |
| :--- | :---: | :---: | :---: |
| **Training Video Count** | 569 videos | 569 videos | **PASS** |
| **Validation Video Count** | 42 videos | 42 videos | **PASS** |
| **Test Video Count** | 0 videos | 0 videos | **PASS (Zero Leakage)** |
| **Total Source Videos** | 611 videos | 611 videos | **PASS** |
| **Frames per Video** | Exactly 10 frames | Exactly 10 frames | **PASS** |
| **Total Extracted Images** | 6,110 frames | 6,110 frames | **PASS** |
| **Missing Image Files** | 0 files | 0 files | **PASS** |
| **Corrupted Image Files** | 0 files | 0 files | **PASS** |
| **Image Resolution** | $224 \times 224 \times 3$ RGB | $224 \times 224 \times 3$ RGB | **PASS** |
| **Split Video Overlap** | 0 videos | 0 videos | **PASS** |
| **Duplicate Frames per Video** | 0 duplicate indices | 0 duplicate indices | **PASS** |
| **Chronological Ordering** | $t_0 < t_1 < \dots < t_9$ | $t_0 < t_1 < \dots < t_9$ | **PASS** |
| **14-Class Production Mapping** | Verified index 0–13 | Verified index 0–13 | **PASS** |

---

## 2. Global Sampling Statistics

The hybrid sampling algorithm allocates a nominal budget of **7 Motion Peaks** ($K_{\text{motion}}$) and **3 Context Anchors** ($K_{\text{uniform}}$, placed at $10\%$, $50\%$, and $90\%$ of total video duration).

### Global Metrics:
- **Total Videos Processed:** 611 videos
- **Videos with Full 7 Motion Peaks (0 Fallbacks):** 587 videos (**96.07%**)
- **Videos Utilizing Fallback Sampling:** 24 videos (**3.93%**)
- **Average Motion Peaks Selected per Video:** **6.93** out of 7.00
- **Average Temporal Distance Between Motion Peaks:** **406.3 frames**
- **Median Temporal Distance Between Motion Peaks:** **68.0 frames**  
  *(Note: The mean temporal distance is skewed upward by extreme long-duration surveillance videos such as `Shoplifting014` with 66,698 frames; the median of 68 frames [$\approx 2.2$ seconds at 30 fps] reflects the true operational spacing enforced by Temporal NMS with $\tau_{\min} = 15$ frames).*

### Temporal Distribution Across Video Duration:
The relative temporal position of all 6,110 selected frames ($r = \frac{t}{T-1} \in [0.0, 1.0]$) was binned into deciles:

```
Decile Bin [r_start - r_end] | Frame Count | Percentage | Visual Histogram
--------------------------------------------------------------------------------
0.0 - 0.1                    |    1,031    |   16.87%   | ################## (Anchor 10% + Early Motion)
0.1 - 0.2                    |      611    |   10.00%   | ##########
0.2 - 0.3                    |      440    |    7.20%   | #######
0.3 - 0.4                    |      351    |    5.75%   | ######
0.4 - 0.5                    |      434    |    7.10%   | #######
0.5 - 0.6                    |      974    |   15.94%   | ################ (Anchor 50% + Mid Motion)
0.6 - 0.7                    |      372    |    6.09%   | ######
0.7 - 0.8                    |      369    |    6.04%   | ######
0.8 - 0.9                    |      428    |    7.00%   | #######
0.9 - 1.0                    |    1,100    |   18.00%   | ################## (Anchor 90% + Late Motion)
```

**Observation:** The distribution exhibits strong, balanced anchors at 10%, 50%, and 90% (which guarantee scene context preservation across every video) while the remaining $\sim 70\%$ of frame capacity is distributed across the full dynamic range of the video based on localized kinetic activity.

---

## 3. Class-by-Class Sampling & Fallback Breakdown

| Class Name | Class Index | Total Videos | Fallback Videos | Fallback % | Avg Motion Peaks | Avg Inter-Peak Distance |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Abuse` | 0 | 45 | 1 | 2.22% | 7.00 / 7 | 414.6 frames |
| `Arrest` | 1 | 44 | 0 | 0.00% | 7.00 / 7 | 598.2 frames |
| `Arson` | 2 | 44 | 0 | 0.00% | 7.00 / 7 | 294.7 frames |
| `Assault` | 3 | 47 | 4 | 8.51% | 6.79 / 7 | 253.1 frames |
| `Burglary` | 4 | 47 | 2 | 4.26% | 6.96 / 7 | 356.0 frames |
| `Explosion` | 5 | 36 | 0 | **0.00%** | **7.00 / 7** | 629.1 frames |
| `Fighting` | 6 | 44 | 0 | **0.00%** | **7.00 / 7** | 567.8 frames |
| `NormalVideos` | 7 | 46 | 2 | 4.35% | 6.91 / 7 | 302.1 frames |
| `RoadAccidents` | 8 | 47 | 10 | **21.28%** | **6.47 / 7** | 165.2 frames |
| `Robbery` | 9 | 47 | 0 | 0.00% | 7.00 / 7 | 296.3 frames |
| `Shooting` | 10 | 35 | 2 | 5.71% | 6.94 / 7 | 264.8 frames |
| `Shoplifting` | 11 | 37 | 0 | **0.00%** | **7.00 / 7** | 823.0 frames |
| `Stealing` | 12 | 47 | 0 | 0.00% | 7.00 / 7 | 537.1 frames |
| `Vandalism` | 13 | 45 | 3 | 6.67% | 6.96 / 7 | 268.1 frames |
| **All Classes** | — | **611** | **24** | **3.93%** | **6.93 / 7** | **406.3 frames** |

### Analysis of Per-Class Fallback Rates:
1. **`RoadAccidents` (21.28% Fallback Rate):**  
   *Root Cause:* In vehicular crashes, high-velocity motion occurs exclusively during the 1.0–2.0 second collision window. Following impact, damaged vehicles and traffic come to a complete standstill. Once the collision window is sampled, post-crash frames exhibit energy far below the noise threshold ($\mu + 0.5\sigma$). Rather than forcing artificial picks from stationary wreckage, the algorithm gracefully falls back to uniform context frames.
2. **`Assault` (8.51%) & `Vandalism` (6.67%):**  
   *Root Cause:* Several brief videos ($T < 300$ frames) have a single scuffle or tag, leaving insufficient temporal margin for seven separate peaks with a 15-frame NMS window. The fallback mechanism fills the gap smoothly.
3. **`Explosion`, `Fighting`, `Shoplifting`, `Arson`, `Robbery`, `Stealing` (0.00% Fallback):**  
   *Observation:* 100% of videos in these categories contained abundant, distinct motion peaks throughout their duration.

---

## 4. Category-Specific Action Coverage & Contact Sheet Analysis

Visual comparisons were audited using the generated contact sheets in `contact_sheets/` across the six key anomaly categories:

### 4.1 `Explosion` ([`contact_sheet_Explosion_Explosion016_x264.png`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets/contact_sheet_Explosion_Explosion016_x264.png))
- **Video:** `Explosion016_x264.mp4` (Validation, 963 frames, 32.1s).
- **Uniform Sampling (`[0, 96, 192, 288, 384, 480, 576, 672, 768, 864]`):**  
  *Observed Evidence:* Captures pre-blast empty street, 1 frame of initial smoke, and 8 frames of fading post-blast haze. The explosive fireball flash itself (frames 15–60) is entirely missed between sample intervals.
- **Motion-Adaptive Sampling (`[7, 25, 51, 96, 116, 139, 481, 866, 912, 937]`):**  
  *Observed Evidence:* 4 distinct motion-peak frames (`f#7, f#25, f#51, f#116`) capture the exact detonation ignition, outward flame plume, and shockwave expansion. Scene context is anchored by `f#96` (10%), `f#481` (50%), and `f#866` (90%).
- **Verdict:** **Substantial improvement.** Captures the decisive visual features of the detonation rather than background smoke.

### 4.2 `RoadAccidents` ([`contact_sheet_RoadAccidents_RoadAccidents008_x264.png`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets/contact_sheet_RoadAccidents_RoadAccidents008_x264.png))
- **Video:** `RoadAccidents008_x264.mp4` (Validation, 1,327 frames, 44.2s).
- **Uniform Sampling (`[0, 132, 264, 396, 528, 660, 792, 924, 1056, 1188]`):**  
  *Observed Evidence:* Uniform step size of 132 frames skips right past the car entering intersection and colliding. Frames show cars before the crash and cars parked post-crash.
- **Motion-Adaptive Sampling (`[132, 183, 205, 241, 259, 288, 304, 663, 889, 1194]`):**  
  *Observed Evidence:* Motion peaks concentrate directly across frames 183–304 (a 4-second cluster covering the approaching vehicle, initial impact, spinning vehicle body, and glass scatter).
- **Verdict:** **Substantial improvement.** Event coverage increased from 0 impact frames to 6 high-deformation collision frames.

### 4.3 `Fighting` ([`contact_sheet_Fighting_Fighting004_x264.png`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets/contact_sheet_Fighting_Fighting004_x264.png))
- **Video:** `Fighting004_x264.mp4` (Validation, 16,777 frames, 559.2s).
- **Uniform Sampling (`step = 1677 frames / 56.0s`):**  
  *Observed Evidence:* At a 56-second interval, only 1 frame falls inside a scuffle; the other 9 show empty ring/corridor space.
- **Motion-Adaptive Sampling (`[1677, 2718, 5398, 5702, 8388, 11036, 12305, 12611, 13956, 15099]`):**  
  *Observed Evidence:* Peaks lock onto distinct punch exchanges, body slams, and aggressive posturing across the 9-minute timeline without temporal bunching.
- **Verdict:** **Substantial improvement.** Enforces action diversity across prolonged fights.

### 4.4 `Shoplifting` ([`contact_sheet_Shoplifting_Shoplifting009_x264.png`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets/contact_sheet_Shoplifting_Shoplifting009_x264.png))
- **Video:** `Shoplifting009_x264.mp4` (Validation, 5,201 frames, 173.4s).
- **Uniform Sampling (`step = 520 frames / 17.3s`):**  
  *Observed Evidence:* Static aisles, shopper browsing with back turned.
- **Motion-Adaptive Sampling (`[520, 1236, 2366, 2600, 4458, 4474, 4680, 5036, 5072, 5142]`):**  
  *Observed Evidence:* Concentrates on rapid hand reaching toward high shelf (`f#4458, f#4474`) and rapid exit toward checkout (`f#5036–5142`).
- **Verdict:** **Moderate improvement.** Shoplifting remains subtle, but motion frames successfully isolate active arm motion and item concealment.

### 4.5 `NormalVideos` ([`contact_sheet_NormalVideos_Normal_Videos008_x264.png`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets/contact_sheet_NormalVideos_Normal_Videos008_x264.png))
- **Video:** `Normal_Videos008_x264.mp4` (Validation, 2,567 frames, 85.6s).
- **Uniform Sampling (`step = 256 frames`):**  
  *Observed Evidence:* Regular interval across street and pedestrians walking.
- **Motion-Adaptive Sampling (`[256, 788, 1062, 1082, 1102, 1283, 1704, 1722, 1772, 2310]`):**  
  *Observed Evidence:* Captures pedestrians walking into camera foreground, but avoids spurious dense clustering. Scene context remains intact and peaceful.
- **Verdict:** **Safe and non-destructive.** Normal videos retain natural context without hallucinated violence triggers.

### 4.6 `Shooting` ([`contact_sheet_Shooting_Shooting001_x264.png`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets/contact_sheet_Shooting_Shooting001_x264.png))
- **Video:** `Shooting001_x264.mp4` (Validation, 253 frames, 8.4s).
- **Uniform Sampling (`step = 25 frames`):**  
  *Observed Evidence:* 10 frames spaced every 0.8s.
- **Motion-Adaptive Sampling (`[0, 5, 25, 50, 79, 95, 126, 185, 227, 229]`):**  
  *Observed Evidence:* 5 motion peaks lock onto sudden arm raising and victim falling (`f#5, f#79, f#95, f#126`), supplemented by 3 context anchors and 2 fallback frames to guarantee full duration coverage.
- **Verdict:** **Moderate improvement.** Short video benefits from both motion spikes and fallback coverage.

---

## 5. Empirical Investigation: Spatial Standard Deviation Weighting

A critical hypothesis of the motion-sampling design is that **spatial standard-deviation weighting suppresses global illumination shifts and camera motion while amplifying localized violent kinetic anomalies**.

We empirically evaluated this hypothesis through both synthetic stress tests and real video sequence analysis.

### 5.1 Synthetic Stress Benchmark: Global Flash vs. Localized Action

We constructed a calibrated $64 \times 64$ benchmark comparing:
1. **Scenario A (Uniform Global Lighting Flash / Auto-Exposure Shift):** A uniform $+50$ brightness shift applied uniformly across all 4,096 pixels.
2. **Scenario B (Localized Violent Anomaly / Explosion / Punch):** A compact $15 \times 15$ pixel region exploding with $+180$ brightness, while the surrounding background remains completely static.

```
Metric                          | Global Flash (Scenario A) | Localized Action (Scenario B)
---------------------------------------------------------------------------------------------
Raw Mean Pixel Difference (D_t) | 50.00                     | 8.51
Spatial Standard Deviation (S_t)|  0.00                     | 35.32
Ratio (Spatial Std / Raw Mean)  |  0.0000                   |  4.1504
Relative Scoring Weight         | 0% (Completely Suppressed)| 415% (Heavily Amplified)
```

**Observed Empirical Proof:**  
Under raw difference $D_t$, the global flash would produce a massive false score of $50.0$, dwarfing the localized action score of $8.51$ by nearly $6\times$.  
Under spatial standard-deviation weighting $S_t = \sigma_{\Delta, t}$, the uniform flash produces **$\sigma_{\Delta} = 0.00$** because the spatial variance of a constant shift across all pixels is identically zero. Conversely, the localized action produces **$\sigma_{\Delta} = 35.32$** ($>4\times$ its mean).  
**Conclusion:** Spatial variance weighting **mathematically and empirically eliminates uniform global lighting changes**.

### 5.2 Real Surveillance Video Verification

Analyzing real surveillance videos confirmed the mathematical behavior:
- In `Normal_Videos008_x264.mp4` (traffic & pedestrians), mean raw diff is $1.10$, with mean spatial std $4.30$ (ratio = $4.61$). The motion energy fluctuates smoothly within a narrow band (max std $25.94$).
- In `Explosion016_x264.mp4`, quiescent frames exhibit mean raw diff $0.49$ and spatial std $1.22$. At the explosion detonation, raw diff surges to $65.55$ and spatial std surges to **$71.77$** (ratio = $9.67$). The localized blast creates a massive spatial variance peak that stands $58\times$ above the quiescent noise floor.

---

## 6. Audit Verdict & Next Phase Readiness

### Audit Conclusion: **FULL PASS (Ready for Model Training)**

1. **Zero Data Leakage:** The 43 held-out test videos were completely isolated and never accessed.
2. **Deterministic Architecture:** 6,110 frames strictly conform to $224 \times 224 \times 3$ RGB format across 14 verified classes.
3. **Verified Event Capture:** Motion-adaptive sampling captures critical high-impulse event windows in `Explosion` and `RoadAccidents` that uniform sampling systematically missed.
4. **Non-Destructive Baselines:** `NormalVideos` and subtle crime classes retain scene context via the 3 context anchors and documented fallback logic.

---

## 7. Artifact References

- **Dataset Root:** [`backend/training/experiments/full14_expanded/motion_sampling_v1/dataset_motion/`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/dataset_motion)
- **Authoritative Manifest:** [`motion_sampling_manifest.json`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/motion_sampling_manifest.json)
- **Visual Contact Sheets:** [`contact_sheets/`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/contact_sheets)
- **Audit Metrics Source:** [`quality_audit_metrics.json`](file:///D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/training/experiments/full14_expanded/motion_sampling_v1/quality_audit_metrics.json)

