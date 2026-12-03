# VioDetect v3 — Upgrade Plan (Phase 0 output)

Status: **awaiting approval**. No code has been changed. Everything below is based on
reading the repository and querying the Hugging Face Hub on 2026-12-03.
Compute times are **estimates** (marked "est."), not measurements. Phase 6 measures them.

---

## 1. Audit: what the prompt says vs. what the repo contains

| # | Claim in master prompt | Verified? | Finding |
|---|---|---|---|
| 1 | Frontend React 18 + TS + Vite :8080, `predictionApi.ts`, `usePrediction`, `useWebcam`, `types/index.ts` | ✅ | As described. API base `VITE_API_URL` or `http://127.0.0.1:5000`. |
| 2 | Flask 3 + CORS :5000, 4 blueprints, SQLite `detections` + `settings` | ✅ | `backend/venv` is **Python 3.11.9**, Flask 3.0.2, TF/Keras 2.15. |
| 3 | 14 alphabetical classes in `utils/constants.py` | ✅ | Exact match. |
| 4 | V2 = ResNet50 frozen, GAP→Dense256→Dropout0.5→Dense14 | ✅ | `model/best_cnn_model.h5` is **byte-identical** to `full14_expanded/models/best_cnn_model_v2.h5`. V2 is production. |
| 5 | Video: 30 uniform frames, Top-3 pooling, Normal override 0.35 | ✅ | `prediction_service.py`. |
| 6 | Webcam: one frame per request, 0.45 override, majority of last 10 | ✅ with caveats | (a) The frontend sends **1 frame/s** (`useWebcam.ts:160`), so "16 frames ≈ 2 s" would really be 16 s. (b) The smoothing `deque` lives on a module-level singleton, so it is **shared by all clients/tabs**. (c) Every webcam frame is written to SQLite and runs the alert logic once per second. |
| 7 | Dataset V2: 654 videos, 569/42/43, 10 frames/video | ✅ with correction | Test = 3 per crime class + **4 NormalVideos** (not 3). Train = 195 baseline (`full14_v1`) + 374 expansion videos. |
| 8 | Results: 65.12 % acc, 60.53 % macro-F1, val 66.9 %, train 78.7 % | ✅ | `final_test_report.md`. Note the 95 % CI on 43 videos is about ±14 pts (binomial), so "65 %" means roughly 51–79 %. Explosion and Shoplifting score 0 F1. |
| 9 | "No temporal modelling" | ⚠️ partly | Production has none, but **temporal experiments were already tried**. `temporal_gru_v1` (BiGRU on frozen ResNet50 30×2048 features, 195 train videos) overfit badly: train acc 100 %, best val acc 26 %, best-epoch val 9.5 %. `motion_sampling_v1` reached val 66.9 %, no gain. Lesson: a temporal head on ~200 videos with ImageNet features overfits. V3 must use far stronger features, many more videos, and heavy regularisation. |
| 10 | Official test = "290 anomaly videos" | ❌ | `Anomaly_Test.txt` = **140 anomaly + 150 Normal**. Per-class counts are very uneven: Abuse 2, Assault 3, Arrest/Fighting/Robbery/Stealing/Vandalism 5, Arson 9, Burglary 13, Explosion 21, Shoplifting 21, RoadAccidents 23, Shooting 23. It is a good **binary / frame-AUC** benchmark but a poor 14-class benchmark. |
| 11 | "Full UCF-Crime ≈1,900 videos" | ✅ | `mteb/ucf-crime` = 950 anomaly (25.7 GB) + 800 Training_Normal (73.4 GB) + 150 Testing_Normal (4.7 GB). `jinmang2/ucf_crime` has the split files, temporal annotations and `Normal_Videos_for_Event_Recognition.zip` (1.07 GB). |
| 12 | V2 test videos are clean | ❌ **leak** | The baseline download (`full14_v1/download_full14.py`) filtered with the *Action-Recognition* train lists, not `Anomaly_Train.txt`. As a result, **40 V2-train and 13 V2-val videos are in the official Anomaly_Test set**, and 10 of the old 43 test videos are too. Any V2 number on the official test must be computed on the 250-video subset V2 never saw, and I will report it that way. |
| 13 | — | ⚠️ new | `.gitignore` does **not** ignore `node_modules/`, `dist/`, `**/raw/`, `*.mp4`, `*.h5`, `*.npy`, `*.pt`, or `cached_features/`. The project folder is untracked and there are no commits yet. A naive `git add` would try to commit ~30 GB. This must be fixed before the first per-phase commit. |
| 14 | — | ⚠️ new | `/predict` saves uploads to `tempfile.gettempdir()` (C:, 25 GB free) under the user-supplied filename, so concurrent uploads with the same name collide. V3 moves temp files to a D: work directory with unique names. |

## 2. Hardware

| Item | Value |
|---|---|
| OS | Windows 11 Home 10.0.26300 |
| CPU | Intel i5-1135G7, 4 cores / 8 threads |
| RAM | 8 GB |
| GPU | **NVIDIA GeForce MX450, 2 GB VRAM** (driver 527.99, CUDA 12.0) + Intel Iris Xe |
| Python | backend venv 3.11.9 (system Python 3.14 is not used) |
| Disk | **D: 835 GB free**, C: 25 GB free |

**Verdict: no usable GPU for heavy work (2 GB is below the 8 GB threshold).**
- **Feature extraction (Phase 2) and LoRA fine-tuning (Phase 4) run on Kaggle** (T4×2 or P100, 16 GB, 12 h sessions). I will supply notebooks that stream videos from the Hub, extract features and delete the video, so Kaggle's 20 GB working disk is enough. Output is one `features_*.tar` per backbone (est. 1–2 GB) that you download into `backend/training/v3/features/`.
- **Local work:** temporal-head training on cached features (est. minutes per fold on CPU), evaluation, and API inference.
- **Local inference:** VideoMAE-B in fp16 should fit in 2 GB at batch 1–4. I will benchmark it. If it fails, the CPU fallback is slow (est. 30–90 s per uploaded video), and the mitigation is fewer segments at inference (16 instead of 32).
- All caches (`HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR`, `TMP` for the app) go on **D:**. Nothing heavy goes on C:.

## 3. Benchmark protocol (changed from the master prompt)

UCF-Crime ships an official **14-class Action-Recognition protocol**: 4 folds, 50 videos per class, 38 train / 12 test per class per fold, with Normal taken from `Normal_Videos_event`. This is better than a home-made 5-fold for three reasons: it is balanced, it is the published protocol, and it gives 168 test videos per fold instead of 43.

| Purpose | Split | Metrics |
|---|---|---|
| **Primary 14-class score** | Official AR 4 folds (mean ± std) | accuracy, **macro-F1**, macro P/R, per-class F1, 14×14 confusion |
| Anomaly detection | Official Anomaly_Train → Anomaly_Test (290) | **frame-level AUC** (temporal annotations), binary Violent/Non-Violent acc + ROC-AUC, per-class F1 (with support shown) |
| Continuity with V2 | Old 43-video test, V3 head trained on V2's exact 569+42 videos | acc, macro-F1 (V2 vs X-CLIP zero-shot vs V3) |
| V2 on official test | The 250 Anomaly_Test videos V2 never saw | as above (40 leaked videos excluded and listed) |

Model selection inside each fold uses a stratified inner validation split, with early stopping on macro-F1. Test folds are never used for tuning. Because features are cached, each protocol trains its own head in minutes. The **deployed** model is trained on everything except Anomaly_Test, so its AUC stays reportable.

## 4. Data plan (Phase 1)

Already on disk: 655 unique videos (`full14_v1`, `full14_v2`, `full14_expanded`, `focused_v1`, plus the HF cache at `D:\huggingface_cache\ucf-crime`). The download script reuses them by SHA-256.

| To fetch | Videos | Size (Hub metadata) |
|---|---|---|
| Remaining anomaly videos (all 950) | ~400 | ~13 GB est. (25.7 GB total minus what is cached) |
| Testing_Normal (needed for Anomaly_Test) | 150 | 4.7 GB |
| Normal_Videos_for_Event_Recognition (needed for AR protocol) | 50 | 1.07 GB |
| Training_Normal, capped sample (MIL negatives) | 200 | ~18 GB est. (avg 92 MB each) |
| **Total new** | | **~37 GB est.** → **needs your OK (>20 GB)** |

If the data goes to Kaggle only, nothing large lands locally; you would download features only. A local copy is still useful for the API evaluation scripts and for the old-43 comparison.

Sampling: T = 32 segments per video, one 16-frame clip per segment, stride chosen from FPS so each clip spans ~2 s (most UCF-Crime videos are 30 fps → stride 4). Resize short side to 224, then center crop. Multi-crop + flip at test time.

## 5. Model plan

**Backbones (all verified on the Hub today):**

| Role | Model ID | Why |
|---|---|---|
| Primary clip encoder | `MCG-NJU/videomae-base-finetuned-kinetics` | Native `transformers`, 16-frame clips, motion-aware, 87 M params (feasible for local fp16 inference) |
| Frame encoder | `google/siglip2-base-patch16-224` | Strong semantics (fire, smoke, weapons, vehicles, shelves). Base size keeps local inference viable |
| Zero-shot baseline | `microsoft/xclip-base-patch32` | Needs no training |
| Plateau step 1 (Kaggle only) | `facebook/vjepa2-vitl-fpc16-256-ssv2`, `google/siglip2-so400m-patch14-384` | Too heavy for 2 GB; only adopted if CV macro-F1 improves *and* a deployable path exists |
| Also available | `OpenGVLab/VideoMAEv2-Base` (pretrain-only, `trust_remote_code`) | Fallback |

**Temporal head (`temporal_mil.py`):** input [B, 32, D_vmae + D_siglip], with LayerNorm per stream then projection to 256. Two encoders are compared: a 2-layer Transformer (4 heads, dropout 0.3) and an MTN-style multi-scale dilated conv. Each segment gets an anomaly score s_t and 14-class logits. The video prediction pools logits over the top-k (k=3) segments by s_t. Losses: CE with label smoothing 0.1 + class weights (focal loss compared against it), plus the Sultani MIL ranking loss with smoothness and sparsity terms, plus an optional binary head.

**Anti-overfitting (lesson from `temporal_gru_v1`):** small head (<1 M params), feature dropout, mixup on features, temporal jitter (random segment offsets when 2 cached views exist), weight decay 1e-2, early stopping on macro-F1, and a 4-fold ensemble.

Order of escalation if accuracy plateaus, per your rules: bigger features → more videos → head tuning → fold ensemble → LoRA (Phase 4, Kaggle).

## 6. Serving plan (Phases 5, 7, 8)

- `MODEL_BACKEND = "v3" | "v2"` in `config.py`. The TF V2 model stays untouched as the fallback.
- **Dependency isolation:** create a new `backend/venv-v3` (Torch + transformers + decord + onnxruntime). I will not mix Torch into the TF venv. In v3 mode the app imports TF lazily, only if v2 is selected.
- Learned threshold and temperature live in `model/v3/calibration.json`, replacing 0.35 and 0.45.
- `/predict` returns the same three fields plus `top3`, `anomaly_timeline`, `event_window`, `model_version`.
- **Webcam:** keep `POST /predict-frame` accepting `{image}`. Add optional `session_id` and `images: [...]` (a burst of frames). **This needs one small frontend change:** capture at ~8 fps at 224 px and send a batch of 8 frames every second, so the 16-frame buffer really covers 2 s. The buffer, EMA and hysteresis state become per-session. History and alerts fire only on state changes, not every second.
- DB: `ALTER TABLE detections ADD COLUMN model_version TEXT DEFAULT 'v2'`, guarded by a `PRAGMA table_info` check. **This changes the schema, so I will ask again before Phase 7.**

## 7. Realistic expectations

The UCF-Crime paper reported 14-class AR accuracies in the 20s % (C3D / TCNN) on this protocol. Modern video foundation features should do much better, but I won't promise a number. Expected pattern:
- **Strong:** Arson, Explosion, RoadAccidents, Shooting (distinct visual cues), and Normal vs crime.
- **Weak:** Stealing / Shoplifting / Burglary / Robbery and Assault / Fighting / Abuse. These are near-identical in low-res CCTV and differ mostly by context. Expect them to remain the main confusion blocks even in V3.
- V2's 65 % on 43 videos is not comparable to an AR-fold score. Section 3's continuity row exists so the comparison is apples-to-apples.

## 8. Timeline (estimates)

| Phase | Where | Est. time |
|---|---|---|
| 1 Data + manifests + stats | local download (~37 GB) or Kaggle | 1–3 h of download, depending on bandwidth |
| 2 Features VideoMAE-B + SigLIP2-B (~1,350 videos × 32 clips) | Kaggle T4 | 3–6 h session (decode-bound) |
| 2 X-CLIP zero-shot | Kaggle | < 1 h |
| 3 Temporal head, 2 encoders × 2 losses × 4 folds | local CPU | < 1 h total |
| 4 LoRA VideoMAE (optional) | Kaggle | 6–10 h; only if Phase 3 plateaus |
| 5–6 Calibration + evaluation | local | < 1 h |
| 7–9 Backend, frontend, tests, docs | local | — |

## 9. Risks

1. **2 GB GPU:** local fp16 inference may OOM. Mitigations: batch 1, 16 segments, or a CPU/ONNX path with slower uploads.
2. **8 GB RAM:** feature training must stream from disk. At ~1,350 videos × 32 × 1,536 floats ≈ 260 MB fp32, this is fine.
3. **Kaggle quotas** (30 GPU h/week, 12 h sessions): extraction is resumable per video.
4. **Label noise / tiny classes in Anomaly_Test** (Abuse 2 videos): per-class numbers there are reported with support and not over-interpreted.
5. **decord on Windows / Python 3.11:** wheels exist for 0.6.0. PyAV is the fallback.
6. **Dataset licence:** UCF-Crime is for research use. This is fine for this project, but worth knowing if it is ever deployed commercially.

## 10. Decisions needed before Phase 1

1. Approve the **AR 4-fold protocol** as the primary 14-class benchmark (instead of a home-made 5-fold)?
2. Approve **~37 GB of downloads** to D: (or Kaggle-only features)?
3. Approve **Kaggle** for feature extraction (and do you have a Kaggle account with phone verification for GPU)?
4. Approve the small **webcam capture change** (8 fps bursts) and a separate `venv-v3`?
5. Approve fixing `.gitignore` and making the first commit of the project folder (code only, with no data, models or node_modules)?
