# VioDetect v3 — Phase 1–3 results and Phase 4 plan

Status: 2026-12-03. Every number below comes from a run folder under
`backend/training/v3/runs/` (`summary.md`, `summary.json`, `*/test_metrics.json`) or a log
under `backend/training/v3/logs/`. Model and config choices were made on **validation data
only**; test folds were scored once, after training.

## 1. Data and features

| Item | Value |
|---|---|
| Videos with features | 1,450: 950 anomaly, 150 Testing_Normal, 300 Training_Normal (frozen random sample), 50 Event-Recognition Normal |
| Backbones (pinned revisions) | VideoMAE-B Kinetics-400 (768-d), SigLIP2-B/16-224 (768-d, mean of 4 frames per segment), X-CLIP-B/32 zero-shot (14 fixed prompts) |
| Sampling | 32 equal segments per video, one 16-frame clip (~2 s) at each segment centre |
| Extraction | Kaggle T4, 2,855 s wall time, 0 errors; verified by `extract/verify_features.py` (all shapes, revisions, finite values; every official split fully covered) |
| Local/Kaggle parity | Local MX450 / torch 2.5.1 vs Kaggle T4 / torch 2.11 on 3 videos: cosine 1.00000 per segment (VideoMAE, SigLIP), X-CLIP segment argmax agreement 97–100% (`logs/parity_check.json`) |

Dataset statistics (durations, fps, resolution, split counts, duplicates, leakage checks): see
`docs/v3_dataset_stats.md`. All 1,450 videos are on disk and decode (0 corrupt, 0 missing; 320×240, 30 fps except 5 at 25 fps).

### Duplicates found in UCF-Crime (`data/duplicates.py` → `data/duplicates.json`)

Content duplicates were found two ways: identical SHA-256 on the Hub, and VideoMAE feature cosine ≥ 0.995.
- **49 of the 50 Event-Recognition Normals are byte-identical to Testing_Normal videos**, i.e. to Normal videos in Anomaly_Test.
- `Assault050` = `Robbery138`: the same file under two different labels.
- Training_Normal 221 = Testing_Normal 597, and Training_Normal 654 = Testing_Normal 894. These are train→test copies inside the official Anomaly split.
- A few near-copies (cos 0.995–0.999), e.g. `Arrest009` ≈ `Shooting015`.

Every `ar` / `anomaly` split now drops training videos whose content appears in the test set, and collapses duplicates inside the training pool. Test sets are never changed. The AR folds were barely affected (one near-copy in folds 1–2). Anomaly_Train lost 4 test copies and 4 internal duplicates.

## 2. Phase 3 head

Inputs are frozen segment features of shape [32, D]. The head is LayerNorm → Linear(D, H) → GELU, then one residual temporal Conv1d (k=3), then attention-MIL pooling feeding a shared 14-class classifier, plus a per-segment anomaly score trained with a top-3 MIL loss. Training uses AdamW, label smoothing 0.1, balanced class weights, and feature-level augmentation (temporal crop, segment drop, noise). Early stopping uses validation macro-F1. The baseline is a linear probe on mean-pooled features.

## 3. Primary benchmark: UCF-Crime Action-Recognition, 4 official folds

Each test fold is 168 videos (12 per class). Validation is out-of-fold over the full training list (4 stratified members per fold, each validated on a different quarter), and each fold's test score is the mean of the 4 members. Values are mean ± sample std over the 4 folds.

| Config | Val macro-F1 (selection) | Train−val gap | Test macro-F1 | Test acc | Test top-3 | Binary ROC-AUC |
|---|---|---|---|---|---|---|
| **s1 MIL VideoMAE+SigLIP, hidden 128 (selected)** | **0.510 ± 0.012** | 0.47 | **0.493 ± 0.015** | 0.497 ± 0.022 | 0.768 ± 0.022 | 0.965 |
| b3 linear VideoMAE+SigLIP | 0.505 ± 0.015 | 0.43 | 0.463 ± 0.027 | 0.470 | – | 0.980 |
| b1 linear SigLIP only | 0.503 ± 0.017 | 0.34 | 0.460 ± 0.065 | 0.472 | – | 0.980 |
| s2 = s1 with hidden 64 | 0.494 ± 0.024 | 0.48 | 0.465 ± 0.037 | 0.475 | – | 0.969 |
| s3 = s2 + input dropout 0.5 | 0.494 ± 0.024 | 0.44 | 0.475 ± 0.027 | 0.485 | – | 0.977 |
| b4 MIL SigLIP only | 0.491 ± 0.018 | 0.43 | 0.472 ± 0.033 | 0.481 ± 0.027 | 0.743 ± 0.016 | 0.974 |
| s5 = s4 + average of 5 best epochs | 0.482 ± 0.015 | 0.46 | 0.474 ± 0.024 | 0.482 | – | 0.979 |
| s4 = s3 + select on val loss | 0.471 ± 0.016 | 0.38 | 0.450 ± 0.013 | 0.466 | – | 0.982 |
| b2 linear VideoMAE only | 0.419 ± 0.014 | 0.48 | 0.383 ± 0.024 | 0.391 | – | 0.938 |
| X-CLIP zero-shot (same test videos) | – | – | 0.188 ± 0.012 | 0.238 ± 0.013 | – | 0.731 |

Binary accuracy is not reported on these folds. Only 12 of 168 test videos per fold are Normal, so predicting "Violent" for everything already scores 0.929.

Findings:
- SigLIP appearance features carry most of the signal: a SigLIP-only linear probe scores 0.503, against 0.419 for VideoMAE only. VideoMAE plus the MIL head add about 0.01 on validation.
- Every regularisation step (smaller head, stronger dropout, selecting on validation loss, checkpoint averaging) narrowed the train-minus-val gap but did not improve validation macro-F1.
- Training macro-F1 reaches about 1.0 within 10 epochs in every run. The bottleneck is data: about 32 training videos per class.

### Per-class test F1 (mean ± std over folds)

| Class | s1 (selected) | b4 MIL SigLIP | b1 linear SigLIP |
|---|---|---|---|
| Abuse | 0.50 ± 0.15 | 0.58 ± 0.06 | 0.52 ± 0.15 |
| Arrest | 0.48 ± 0.09 | 0.52 ± 0.12 | 0.47 ± 0.14 |
| Arson | 0.68 ± 0.04 | 0.53 ± 0.09 | 0.48 ± 0.06 |
| **Assault** | **0.11 ± 0.08** | 0.21 ± 0.10 | 0.26 ± 0.20 |
| Burglary | 0.53 ± 0.05 | 0.49 ± 0.12 | 0.43 ± 0.09 |
| Explosion | 0.64 ± 0.10 | 0.63 ± 0.11 | 0.59 ± 0.16 |
| **Fighting** | **0.33 ± 0.08** | 0.36 ± 0.13 | 0.30 ± 0.13 |
| NormalVideos | 0.72 ± 0.08 | 0.68 ± 0.06 | 0.72 ± 0.06 |
| RoadAccidents | 0.40 ± 0.11 | 0.43 ± 0.12 | 0.46 ± 0.07 |
| Robbery | 0.64 ± 0.17 | 0.61 ± 0.16 | 0.59 ± 0.19 |
| **Shooting** | **0.30 ± 0.15** | 0.23 ± 0.15 | 0.22 ± 0.14 |
| Shoplifting | 0.63 ± 0.18 | 0.66 ± 0.21 | 0.67 ± 0.19 |
| Stealing | 0.49 ± 0.07 | 0.43 ± 0.12 | 0.45 ± 0.03 |
| Vandalism | 0.45 ± 0.17 | 0.26 ± 0.07 | 0.28 ± 0.09 |

Largest confusions for s1, as video counts pooled over the 4 test folds (`runs/s1_mil_vs_h128/confusion_matrix.png`):
- Assault → Fighting 15 of 48; Fighting → Assault 12
- Shoplifting → Robbery 9
- Abuse → Arrest 7 and → Assault 7
- RoadAccidents → Explosion 7
- Shooting spread over most classes
- Vandalism → Stealing 6; Stealing → RoadAccidents 6

### Group-level accuracy

Groups: Theft = Stealing/Shoplifting/Burglary/Robbery; Violence = Fighting/Assault/Abuse; Fire = Arson/Explosion; all other classes stay separate.

| | s1 | b4 |
|---|---|---|
| Top-1 (14 classes) | 0.497 ± 0.022 | 0.481 ± 0.027 |
| Top-3 (14 classes) | 0.768 ± 0.022 | 0.743 ± 0.016 |
| Group accuracy | 0.612 ± 0.024 | 0.560 ± 0.030 |

| Group recall (pooled) | s1 | b4 | s1's main confusion |
|---|---|---|---|
| Theft (n=192) | 0.77 | 0.68 | → Violence 12 |
| Violence (n=144) | 0.58 | 0.51 | → Theft 23 |
| Fire (n=96) | 0.71 | 0.66 | → Vandalism 8 |
| NormalVideos (48) | 0.69 | 0.71 | → Theft 4 |
| Arrest (48) | 0.50 | 0.54 | → Violence 11 |
| RoadAccidents (48) | 0.42 | 0.48 | → Fire 9 |
| Vandalism (48) | 0.46 | 0.29 | → Theft 10 |
| Shooting (48) | 0.27 | 0.23 | → Theft 13 |

Assault↔Fighting confusion disappears at group level; most remaining errors are Violence↔Theft and Shooting.

## 4. Anomaly protocol: official Anomaly_Train → Anomaly_Test (290 videos)

Config: MIL VideoMAE+SigLIP (as s1, single model). Training: 936 videos, validation 166. The 500 Training_Normal videos that were not sampled are not used.

| Metric | Head | X-CLIP zero-shot |
|---|---|---|
| Video-level binary ROC-AUC (Violent vs Non-Violent) | **0.954** | 0.730 |
| Frame-level AUC (MIL segment score, standard UCF-Crime protocol) | **0.845** | 0.711 |
| Binary accuracy at an uncalibrated 0.5 threshold | 0.710 | 0.483 |
| 14-class accuracy / macro-F1 | 0.634 / 0.330 | 0.203 / 0.128 |

The threshold is calibrated on validation data in Phase 5. Per-class 14-class numbers on Anomaly_Test are noisy because some classes have only 2–5 test videos.

## 5. V2 comparison on V2's own split, and why the old 43-video set is contaminated

The s1-architecture single model was trained on V2's exact 569 training / 42 validation videos, matched to v3 IDs by SHA-256, and tested on the old 43:

| | v3 | V2 | Production baseline | X-CLIP |
|---|---|---|---|---|
| All 43 | 41.9% | **65.1%** (28/43) | 60.5% (26/43) | 27.9% |
| The 33 also in Anomaly_Train | 42.4% | **84.8%** (28/33) | 78.8% (26/33) | 24.2% |
| The 10 in Anomaly_Test | 3/10 | **0/10** | **0/10** | – |

Both V2 and the production model it was warm-started from (`backend/model/best_cnn_model.h5`) are right on about 80–85% of the old-test videos that belong to Anomaly_Train, and on none of the 10 that belong to Anomaly_Test. A model that is 60–65% accurate everywhere would score 0/10 with probability about 10⁻⁴.

Content leakage was ruled out: no duplicate or near-duplicate between V2's training and test videos, and nearest-neighbour appearance similarity is the same for both groups. The most likely explanation is that the production model was trained on frames of Anomaly_Train videos. The 14 class names, including `NormalVideos`, match the widely used Kaggle UCF-Crime frames dataset, which is organised by the Anomaly_Train/Anomaly_Test split. The repo does not document the baseline's training data, so this is strong statistical evidence, not proof.

**Consequence:** V2's 65.12% overstates its accuracy on unseen video. The fair V2-vs-v3 comparison is on Anomaly_Test minus the 53 Anomaly_Test videos V2 trained or validated on, which is Phase 6 and needs the local videos.

## 6. Local inference cost on the MX450 (2 GB)

Measured with nothing else on the GPU (smoke test, after warm-up), per video, 32 segments, one backbone per process:

| Backbone | GPU s/video | Peak GPU memory |
|---|---|---|
| VideoMAE-B | 46 | 0.56 GB |
| SigLIP2-B | 19 | 1.05 GB |
| X-CLIP-B/32 | 13 | 0.76 GB |

The three backbones cannot be loaded together on 2 GB; at inference each backbone has to run in turn. The head adds under 0.1 s.

---

## 7. Phase 4 plan: accuracy push

Rules for every step:
- Choose on validation only; the AR 4-fold benchmark stays the official, unchanged protocol.
- Report per-class F1, top-3 and group accuracy every time.
- Only one heavy GPU job at a time.

Each option's estimated local inference time is in section 7.1.

| # | Step | Where | Time / cost (estimates) | Expected effect |
|---|---|---|---|---|
| 4.1 | **Text-initialised classifier and SigLIP zero-shot.** Encode prompts for the 14 classes with SigLIP2-B's text tower (CPU, ~2 min). Report SigLIP zero-shot as a new baseline. Then train the linear/MIL classifier initialised from the text embeddings, with L2 pull-back to the initialisation; choose on OOF validation. | local GPU (light) | ~10 min per config × 3 configs ≈ 30 min; 0 Kaggle h | Helps rare and confusable classes most (Assault, Shooting); free at inference |
| 4.2 | **Final app model on all non-test data.** All anomaly videos outside Anomaly_Test plus all Normal videos outside it, with duplicates purged: ≈ 1,100 videos, ~2× the AR training set. 4-member ensemble, OOF validation. Honest held-out score on Anomaly_Test (290). Candidates: winners of 4.1 and 4.3. | local GPU | ~10–20 min per candidate; 0 Kaggle h | More data per class; the AR benchmark is unchanged and reported separately |
| 4.3 | **SigLIP2-so400m/14-384 features** (approved). Timing run first, then a full run on both GPUs. Notebook: `kaggle/viodetect_v3_features_so400m.ipynb`; steps in `docs/v3_kaggle_guide.md` → "Stronger features". | Kaggle | Timing ≈ 0.3–0.4 Kaggle h. Full run **estimate** ≈ 2 h on T4×2 (compute ~19× SigLIP2-B: ~6 GPU-s/video, 2.4 GPU-h, split over 2 GPUs). Output ≈ 110 MB. | Largest expected single gain, since SigLIP carries the signal; inference cost is the catch (§7.1) |
| 4.4 | **Flip and multi-crop views of SigLIP2-B.** Extractor change: 6 views per segment (centre, 2 side crops, plus each flipped). Use them as **training augmentation** (no inference cost); test-time augmentation is optional. This needs new extraction, because the current features hold only one view. | Kaggle | ≈ 1–1.3 Kaggle h (download/decode bound; GPU ~0.75 h) | Typically small but consistent gains; doubles effective training data |
| 4.5 | **Person-centric crops** for Assault/Fighting/Shooting (estimate only, not planned yet). Run a person detector on 4 frames per segment, crop the union box of the people, encode with SigLIP. | Kaggle | ≈ 1–1.5 Kaggle h (re-decode dominates; detector ~3–5 ms/frame on T4 for 186k frames) | Targets the Violence-group confusions; **licence:** Ultralytics YOLO is AGPL-3.0, so for an app prefer RT-DETR (Apache-2.0, `transformers`) or torchvision detectors (BSD-3) |
| 4.6 | **XD-Violence** for weak classes (plan only; see 7.2). | – | – | Domain gap and licence risk; no Assault class |

Suggested order: 4.1 → 4.2 (both local, cheap) → 4.3 timing → 4.3 full → 4.4. 4.5 and 4.6 only if Assault, Fighting and Shooting stay weak.

### 7.1 Expected local inference time per option (MX450, per uploaded video)

These scale the measured numbers above linearly with compute and with the number of segments. They are **estimates**, except the first two rows' 32-segment values, which are measured. Accuracy with 8 segments is untested.

| Option | 32 segments | 8 segments | Webcam (one 2-s burst = 1 segment) |
|---|---|---|---|
| s1 (VideoMAE + SigLIP2-B) | ~65 s (measured: 46 + 19) | ~16 s | ~2 s |
| SigLIP2-B only (b1/b4, 4.1 text-init) | ~19 s (measured) | ~5 s | ~0.6 s |
| + 4.4 views as training augmentation only | ~19 s | ~5 s | ~0.6 s |
| + 4.4 test-time augmentation (6 views) | ~115 s | ~29 s | ~3.6 s |
| + 4.5 person crops (detector + 2nd SigLIP pass) | ~40 s | ~10 s | ~1.3 s |
| SigLIP2-so400m (4.3) | ~6 min | ~1.5 min | ~11 s (not real-time) |

SigLIP2-so400m's vision tower in fp16 is ~0.8 GB and should fit on 2 GB, but it is too slow for uploads or webcam on this laptop. If it wins on validation, the deployable options are fewer segments, a distilled SigLIP2-B head trained on so400m outputs, or serving on a stronger GPU.

### 7.2 XD-Violence: facts and plan (no download yet)

- **Content:** 4,754 untrimmed videos, 217 h, from movies, YouTube, sports and news, so mostly **not CCTV**. Labels are video-level and multi-label: Abuse, Car accident, Explosion, Fighting, Riot, Shooting.
- **Overlap with our 14 classes:** Abuse, Explosion, Fighting, Shooting, and RoadAccidents (as Car accident). **There is no Assault class.** Riot has no counterpart.
- **Licence:** the official page (roc-ng.github.io/XD-Violence) gives download links (Baidu, OneDrive) but **no licence text**. The videos are third-party copyrighted footage, so treat the data as research-only and not for a deployed or commercial app. The `jherng/xd-violence` Hugging Face mirror is tagged MIT, but that covers only its loader and C3D features (6.55 GB), not the videos.
- **Size:** the official archive size is not stated on the page. The largest third-party mirror (`duongve/XD_violence_dataset`, 90.6 GB in total) mixes several fight datasets with unclear provenance and is not recommended.
- **Plan if used:**
  1. Extract features on Kaggle from the official OneDrive training videos, streaming as before; time is roughly proportional to 217 h of video.
  2. Map Fighting/Shooting/Abuse/Car accident/Explosion to our labels, and drop Riot and multi-label clips.
  3. Use XD only as extra *training* data, with a domain flag.
  4. Evaluate only on UCF-Crime.
- **Risk:** XD-Violence "Fighting" overlaps our Assault/Fighting boundary, so it could increase Assault→Fighting confusion. Decide only on UCF validation.
