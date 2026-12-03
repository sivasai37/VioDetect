# VioDetect-CNN: Dataset and Evaluation Audit Report

## 1. Overview of the Original Dataset

The project's raw video library is located in `backend/training/experiments/full14_v1/raw/`. 

Every class contains exactly **20 original videos** (`.mp4`), providing a total corpus of **280 videos**:

| # | Class Name | Video Count | Primary Activity Type |
| :-: | :--- | :-: | :--- |
| 1 | **Abuse** | 20 | Physical / verbal abuse incidents |
| 2 | **Arrest** | 20 | Law enforcement intervention |
| 3 | **Arson** | 20 | Fire setting / intentional flames |
| 4 | **Assault** | 20 | Physical attacks / ambushes |
| 5 | **Burglary** | 20 | Breaking and entering property |
| 6 | **Explosion** | 20 | Sudden blasts / explosions |
| 7 | **Fighting** | 20 | Hand-to-hand brawls / combat |
| 8 | **NormalVideos** | 20 | Peaceful surveillance footage (safe control) |
| 9 | **RoadAccidents** | 20 | Vehicle collisions / road crashes |
| 10 | **Robbery** | 20 | Armed theft / confrontation |
| 11 | **Shooting** | 20 | Firearm discharges / active shooters |
| 12 | **Shoplifting** | 20 | Retail theft / item concealment |
| 13 | **Stealing** | 20 | Property theft (pickpocketing / unattended) |
| 14 | **Vandalism** | 20 | Property destruction / graffiti |
| **Total** | **14 Classes** | **280 Videos** | **Complete Dataset Library** |

---

## 2. Dataset Distribution Across Splits

The dataset follows a deterministic, video-level partition located in `backend/training/experiments/full14_v1/dataset/` and verified in `temporal_gru_v1/manifest.json`:

| Class Name | Training Split | Validation Split | Test Split (Held-Out) | Total Videos |
| :--- | :---: | :---: | :---: | :---: |
| **Abuse** | 14 | 3 | 3 | 20 |
| **Arrest** | 14 | 3 | 3 | 20 |
| **Arson** | 14 | 3 | 3 | 20 |
| **Assault** | 14 | 3 | 3 | 20 |
| **Burglary** | 14 | 3 | 3 | 20 |
| **Explosion** | 14 | 3 | 3 | 20 |
| **Fighting** | 14 | 3 | 3 | 20 |
| **NormalVideos** | **13** | 3 | **4** | 20 |
| **RoadAccidents** | 14 | 3 | 3 | 20 |
| **Robbery** | 14 | 3 | 3 | 20 |
| **Shooting** | 14 | 3 | 3 | 20 |
| **Shoplifting** | 14 | 3 | 3 | 20 |
| **Stealing** | 14 | 3 | 3 | 20 |
| **Vandalism** | 14 | 3 | 3 | 20 |
| **Total Videos** | **195** | **42** | **43** | **280** |

- **Training**: 195 videos (~70%)
- **Validation**: 42 videos (~15%)
- **Test (Held-Out)**: 43 videos (~15%)

---

## 3. Data Split Leakage Verification

An automated stem-matching verification was performed across all three partitions:
- **Train $\cap$ Validation Overlap**: **0 videos**
- **Train $\cap$ Test Overlap**: **0 videos**
- **Validation $\cap$ Test Overlap**: **0 videos**

Every video file belongs strictly to one split. No frames from any training video appear in the validation or test partitions.

---

## 4. Latest Evaluation: Weakest Classes Identification

From the latest verified production model evaluation (`Full14_v1` using Top-3 frame aggregation across the 43 held-out test videos):

| Rank (Weakest First) | Class Name | Precision | Recall | F1-Score | Primary Failure Mode |
| :-: | :--- | :---: | :---: | :---: | :--- |
| **#1 Worst** | **Explosion** | **0.00** | **0.00** | **0.00** | 0/3 detected. Flash confused with `Arson` (1/3) or washed out as `NormalVideos` (2/3). |
| **#2** | **Shooting** | **0.50** | **0.33** | **0.40** | 1/3 detected. Muzzle flashes and gun gestures are too small for 224×224 frames. |
| **#3** | **Shoplifting** | **1.00** | **0.33** | **0.50** | 1/3 detected. Pocketing merchandise is subtle and easily confused with `Stealing` or `NormalVideos`. |
| **#4** | **RoadAccidents** | **0.50** | **0.67** | **0.57** | 2/3 detected. Crashes confused with stationary cars and normal traffic scenes. |
| **#5** | **NormalVideos** | **0.50** | **0.75** | **0.60** | 3/4 correct, but absorbs violent clips (`Explosion`, `Fighting`) due to the 0.35 override rule. |

*Note on Fighting*: On the test set, `Fighting` scored F1 = 0.80 (2/3 detected). However, 1 test clip (`Fighting018`) and real-world external footage (e.g. `videoplayback (1).mp4`) were completely misclassified as `NormalVideos` because the peaceful background dominated the frame.

---

## 5. Prioritized Data Collection Recommendations

To improve real-world violence detection, new training videos should be acquired in the following order of priority:

### Priority 1: Explosion (Immediate Focus)
- **Why**: Currently achieves **0% recall**. Explosions are sudden flashes lasting only 1–2 seconds.
- **Action**: Add 30–50 short video clips capturing indoor and outdoor blasts, detonation smoke, and shockwaves. Ensure videos are tightly trimmed around the blast event so the model does not learn peaceful street scenes as "Explosion".

### Priority 2: Fighting & Assault (High Impact)
- **Why**: Hand-to-hand brawls feature complex human poses, occlusions, and chaotic motion that easily get lost in background scenes.
- **Action**: Add 40–60 close-range and wide-angle CCTV fight sequences (multiple people grappling, punching, pushing).

### Priority 3: NormalVideos (Safe Control Baseline)
- **Why**: With only **13 training videos**, the AI has only seen 13 specific rooms or street corners. It cannot reliably know what a peaceful park, night street, crowded mall, or parking lot looks like without violence.
- **Action**: Add 100+ diverse normal surveillance videos (busy sidewalks, supermarkets, offices, stairwells, moving traffic) to teach the model invariant peaceful baselines.

### Priority 4: Shooting & Shoplifting (Fine-Grained Actions)
- **Why**: Both actions involve tiny objects (handguns, stolen goods) that standard 224×224 image resizing obscures.
- **Action**: Add high-resolution clips with clear arm/hand motion annotations.

---

## 6. Safety & Model Integrity Confirmation

- **Production Model**: `backend/model/best_cnn_model.h5`
  - SHA-256: `5d50593d57844a8b...b7ce49e6` *(Intact & Unchanged)*
- **Backup Model**: `backend/model/best_cnn_model_backup_before_full14_v1.h5`
  - SHA-256: `eba31aeeaa18c194...9cae3fc3` *(Intact & Unchanged)*
- No code, datasets, weights, or database files were modified during this audit.
