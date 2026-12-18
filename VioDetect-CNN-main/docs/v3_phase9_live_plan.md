# Phase 9: Live Camera (`/live`), plan

Status: approved 2026-12-08, with the decisions below. Steps 9.1–9.5 done (2026-12-18); 9.6 skipped, kept as future work. Each step: tests, commit, short report, then wait.

## Decisions (2026-12-08)
1. **Cadence:** a new tick starts only when the previous one has finished **and** the minimum interval has passed since it started. Default minimum interval **15 s** (cooler laptop). A page setting offers 15 s / 10 s / back-to-back for demos.
2. **Uploads first:** live pauses while any upload job runs or waits.
3. **Incidents:** at most one incident (and alert) per camera per 60 s while it stays flagged (the alert cooldown, keyed on the camera name).
4. **Camera name:** no database change. It goes in the incident's file name and in its job record (`_job.json`).
5. **Capture:** 8 fps, 320×240 JPEG.
6. **(A) False alarms, measured in 9.5:**
   - at least 20 webcam ticks of normal sitting or moving, and at least 3 normal Anomaly_Test videos in the simulated feed;
   - report flagged ticks / total ticks; the threshold is not changed;
   - if false alarms are high, propose an optional "2 flagged ticks in a row" rule with its measured effect, and wait for a decision.
7. **(B) Simulated feed:** its alerts say **"[SIMULATED]"** (Telegram, e-mail, browser), and its incidents show **"Simulated feed"** on the incident page.
8. **Live threshold (decision 2026-12-08, after 9.1):** the live flag threshold is a **separate value**:
   - kept in `backend/inference/live_threshold.json`;
   - until it is fitted it is the fast threshold (0.707), reported everywhere as **"not yet fitted"**;
   - new step **9.4b** fits it on 16-s windows of **validation** videos only (normal and anomalous, several windows per video), at the same target recall as fast mode (0.95), with the 7.3 method. The number of windows and the estimated GPU time are reported first, before running;
   - test-set windows are used **once**, in 9.5, to report the result.
9. **(C) Validation caveat:** live windows (16 s) differ from the full-video setting the threshold was fitted on (validation, whole videos, 16 of 32 segments over the whole video). **Live results are less validated than upload results.** The page and the docs say so.

## How it works
- **One path for both sources.** The webcam (L1) and the simulated feed (L2) both run in the browser: frames are captured from a `<video>` element into a 16-s rolling buffer. A tick sends the buffer to the backend, which analyses it in **fast mode only**.
- **Matching the training sampling.** The training layout is 32 segments over the video. Each segment is a 16-frame clip with stride 4, so about 2 s at 30 fps, centred on the segment; 4 of its frames are used (about 0.67 s apart). Fast mode uses 16 of the 32 segments.
  - The backend treats the window as a virtual 30 fps video, applies the same layout (`training/v3/extract/clip_sampling.py`), and picks the captured frame nearest in time to each target frame.
  - At 8 fps every target frame has a captured frame within 0.0625 s, except in the window's last frame period, where it is within 0.125 s (tested).
  - On a 16-s window the 2-s clips overlap (segments are 0.5 s apart). Whole training videos are minutes long, so their clips don't overlap. This is part of caveat (C).
  - *(Corrected 2026-12-08: the first version of this plan said a clip spans about 0.5 s.)*
  - Preprocessing is the training code (`frames_to_tensor`, `preprocess_siglip`).
- **Frames:** 320×240 JPEG, quality 0.85, the same size as UCF-Crime. About 128 frames (about 1.5 MB) per tick, in one multipart POST, each frame with its capture time in ms.
- **Limits:** at most 160 frames, 200 KB per frame, 8 MB per request.

## Backend endpoints
| Endpoint | Purpose |
|---|---|
| `POST /api/v3/live/analyze` | frames, timestamps, `source` (camera name, validated), `kind` (`webcam` or `sim`), optional `sim_video_id`. Returns p, threshold, flagged, top-3, timeline (seconds within the window), server timings, and the incident id if one was created. Or **409 busy** with a reason. |
| `GET /api/v3/live/sim/videos` | Anomaly_Test videos present on this PC (from the manifest): id, class, duration |
| `GET /api/v3/live/sim/videos/<id>` | streams that MP4 (seekable); only manifest ids, never a path |
| `/api/v3/status` | gains a `live` block: busy reason, uploads waiting |

## GPU policy (MX450, one GPU job at a time)
- **Fast mode only.** `/live` never loads or calls accurate mode.
- **One GPU lock** (`V3Engine.gpu_lock`), held by every upload job, every live tick, and the accurate idle-unload.
- **A live tick never waits.**
  - If the lock is taken, or an upload is running or waiting, it returns 409 at once ("upload analysis running", "live analysis running").
  - Nothing is queued.
- **An upload submitted during a live tick** waits for that tick (at most one analysis), then runs. Live stays paused until the upload queue is empty.

## Latency
- **Estimate from 7.2 (MX450):** encoding the 64 frames takes about 9.7 s (median, warm), and JPEG decoding, upload and the head add less than 1 s. So about 10–11 s from the newest frame to the result.
- **Measured in 9.1** on recorded frames (server side) and in **9.5** end to end (capture to result). The page shows measured values only: last and session median, plus the server breakdown.
- **Worst case, event to flag:** about one tick period plus one analysis.

## Incidents and alerts
- **Flagged** = p ≥ the fast threshold (0.707), the same rule as uploads. Flagged means CRITICAL.
- **On a CRITICAL tick**, if this camera has had no incident in the last 60 s:
  - the 16-s window is written as H.264 MP4 (PyAV `libx264`, plays in browsers), plus the peak snapshot, in the upload and snapshot folders;
  - a job record (`_job.json`) is written with `source`, `kind`, and `live: true`;
  - the incident is created in fast mode (file name e.g. `WEBCAM-1 · live`);
  - the normal alert rules apply. Simulated feed: "[SIMULATED]" in the alert and "Simulated feed" on the incident page, plus the Anomaly_Test ground truth.
- **Later CRITICAL ticks within 60 s:** the tile stays red; no new incident, no new alert.
- **Live runs are kept out of the upload timing statistics.**
- **Delete** removes the clip and snapshot, as for uploads.

## Privacy and memory
- **Browser:** the last 16 s only, about 128 JPEGs (about 1.5 MB) in page memory, dropped as they age out, on Stop, or when leaving the page. Nothing goes to disk or localStorage.
- **Server:** frames in RAM only during their tick, not logged.
- **Only a CRITICAL incident stores the 16-s clip and the snapshot**, until the incident is deleted.
- **Webcam:** starts only on an explicit Start, after the browser's permission prompt. "● REC" is visible while capturing.

## Steps
- **9.1 Backend core:**
  - frames to features with the timestamp resampling, `V3Engine.analyze_frames` (fast only), the shared GPU lock and the busy error;
  - MX450 timing of the server side on recorded frames (no camera).
- **9.2 Live endpoint and incidents:** H.264 clip, snapshot, job record, cooldown per camera, alerts through the existing rules, "[SIMULATED]".
- **9.3 Simulated feed backend:** list and stream Anomaly_Test videos; ground truth on simulated incidents.
- **9.4 Frontend `/live`:** capture, ring buffer, scheduler (15 / 10 s / back-to-back), tile and overlays, readout, p chart, latency, both tabs, the validation caveat (C).
- **9.4b Live threshold:** fit on 16-s windows of validation videos only (see decision 8). Plan, window count and estimated GPU time first, then wait.
- **9.5 Real end-to-end on the MX450:**
  - database copy and `VIODETECT_ALERTS=0`;
  - measured latency (at least 20 ticks per source);
  - false alarms (A);
  - docs, README, browser checklist.
- **9.6 (optional): skipped (decided 2026-12-18 after 9.5)**, kept as future work (see Future work).

## 9.1 Results (2026-12-08)
**Code:**
- `backend/inference/live_frames.py`: input checks, JPEG decode, `window_layout` (timestamps → training layout on a virtual 30 fps video), `features_from_frames`.
- `V3Engine.analyze_live` (fast only; raises `LiveBusy` at once if the GPU is taken).
- `V3Engine.gpu_lock`: taken by upload jobs (`process`), live ticks and the accurate idle-unload. The unload skips, instead of waiting, while a tick runs.
- Tests: `backend/training/v3/tests/test_phase91_live.py`.
  - A 30 fps capture reproduces the training layout exactly.
  - At 8 fps every target frame is within 0.0625 s of a captured frame, and within 0.125 s in the window's last frame period.
  - Plus the input limits, the busy policy, fast-only, and the idle unload skipping.

**MX450 timing, server side** (`python -m inference.live_timing`, output `backend/training/v3/logs/p91_live_timing.json`):
- 20 timed ticks plus 1 warm-up.
- Each tick is a 16-s window from the middle of a local Anomaly_Test video (one per class, then random), 8 fps, 320×240 JPEG quality 85.
- No camera, no database, no alerts.

| per tick | median | min–max |
|---|---|---|
| JPEG decode (128 frames) | 0.40 s | 0.26–0.55 s |
| features (64 frames, SigLIP2-B fp16) | 9.62 s | 9.41–10.06 s |
| head | 0.04 s | 0.02–0.06 s |
| **server total** | **10.05 s** | **9.80–10.63 s** |

- **Data per tick:** 2.4 MB median (1.2–4.0 MB), more than the 1.5 MB estimate (UCF frames are about 19 KB at quality 85). It is within the 8 MB limit.
- **GPU memory during live:** 197 MB allocated, 291 MB peak (fast mode only).
- **Capture to result** adds the browser's JPEG encoding and the upload. It is measured end to end in 9.5.

**Early warning for caveat C (not a measurement):**
- 4 of the 6 normal-video windows in this run were flagged (p 0.72, 0.74, 0.75, 0.79 at threshold 0.707).
- On whole Anomaly_Test videos the false-alarm rate is 10.0% (7.3).
- Six windows are too few to quote as a rate. 9.5 measures it as decided (A), and the threshold stays as it is until then.

## 9.2 Results (2026-12-08)
**Endpoint** `POST /api/v3/live/analyze` (multipart: `frames` as JPEG parts in capture order, `timestamps` as a JSON list of ms, `source`, `kind` = webcam | sim):
- **200:** p, live threshold and whether it is fitted, flagged, top-3, timeline, window, server timings, and `incident` = created | cooldown | null.
- **409:** `busy` = `upload_running` | `upload_waiting` | `gpu_busy`. Never queued; the GPU is not touched when uploads are running or waiting.
- **400:** bad source name, kind, timestamps or frames. **503:** no live engine.
- **`/api/v3/status`** gains `live`: busy reason, live threshold, `threshold_fitted`, `threshold_source`, cooldown.

**Incidents** (`backend/services/live_service.py`):
- A flagged tick creates at most one incident per camera per 60 s.
- The window is written as H.264 MP4 (PyAV `libx264`, `clip.mp4`) plus the peak JPEG, with an `analysis_jobs` row and a `_job.json` holding `live` (camera, kind, simulated, capture times, threshold source).
- The incident page gets `details.live`. A simulated incident takes its ground truth from `live.ground_truth` (set in 9.3).
- Live runs are kept out of the upload timing statistics. Delete removes the clip and snapshot.
- Alerts use the normal rules, with the cooldown keyed on the camera name. Simulated feeds put "[SIMULATED]" in the subject, body and Telegram caption, plus a "not a real camera" line.

**Live threshold:** `backend/inference/live_threshold.json` holds `threshold: null`, `fitted: false`. So the fast threshold 0.707 is used and reported as "not yet fitted".

**Tests:** `backend/training/v3/tests/test_phase92_live.py` (18).

**Model load time (item 2 of the 9.2 review), measured 2026-12-08, nothing changed:**
- **Two fresh processes in a row.** Free RAM before each: 0.7 and then 1.6 GB of 7.8 GB. Chrome about 1.3 GB, VS Code about 0.85 GB, Windows services; Memory Compression at 0.4 GB.
- Windows Update (`TiWorker`) and Defender (`MsMpEng`) were active.

| stage | run 1 | run 2 |
|---|---|---|
| import torch + transformers | 36.3 s | 14.7 s |
| CUDA context | 2.9 s | 1.2 s |
| fast heads | 1.3 s | 0.2 s |
| SigLIP2-B weights → GPU | 43.1 s | 13.9 s |
| warm-up pass | 14.4 s | 7.6 s |
| heads + weights + warm-up ("load") | 58.8 s | 21.8 s |

- **Cause:** memory pressure and a cold file cache. With too little free RAM, Windows drops the file cache and pages, so cold reads of the libraries and weights become slow. Background Update and Defender scans add to it.
- **How the measurements compare:** the 7.2 value (10.9 s) was a warm machine. The 139.9 s in the 9.1 timing run had the same conditions, probably worse.
- **The warm-up pass:** it is a real analysis of 32 frames. On a warm GPU it takes about 5 s, and it adds 2–9 s when cold.
- **Not changed.** Options for later: start the backend with fewer apps open; exclude the venv and the model cache from Defender scanning (your decision).

## 9.3 Results (2026-12-08)
- **`GET /api/v3/live/sim/videos`:** the UCF-Crime Anomaly_Test videos present on this PC, from the manifest. All 290 are present: 150 normal and 140 across the 13 crime classes. Each entry has id, class, file name, duration and size. Normal videos come first; no paths are shown.
- **`GET /api/v3/live/sim/videos/<id>`:** streams the MP4 with Range support, so the browser can seek. Only manifest ids of test videos are accepted; anything else returns 404.
- **A simulated tick (`kind=sim`) must name a listed `sim_video_id`** (else 400, before the GPU). Its incident carries the video's class as **ground truth** ("UCF-Crime Anomaly_Test") and `details.live.sim_video_id`.
- **Code and tests:** `backend/services/sim_videos.py`; tests in `backend/training/v3/tests/test_phase93_sim.py` (8).

## 9.4b Live threshold: method and Kaggle run (prepared 2026-12-08; not yet run)
**Decisions (2026-12-08):**
- Fit stream-style on validation videos only. Option A: Kaggle, full coverage.
- UCF-Crime train/validation labels are per video, so windows are never labelled.

**Data:**
- The final protocol's validation videos: 1,102 = 808 anomalous + 294 normal, 53.9 h. Anomaly_Test is used only once, in 9.5.
- Each video is covered by 16-s windows at most 15 s apart: first at 0 s, last ending at the video's end (`live_windows.window_starts`).
- That gives **13,399 windows** (7,403 anomalous, 5,996 normal), listed in `backend/training/v3/kaggle/live_window_list.json`.

**Pipeline**, identical to the app's live path (`backend/inference/live_windows.py`):
- **Capture:** 8 fps (the frame shown at t is `round(t·fps)`), 320×240, JPEG quality 85.
- **Then:** `check_blobs` → `decode_jpegs` → `window_layout` → `features_from_frames`, with `SiglipVisionEncoder`: SigLIP2-B, pinned revision, fp16 vision tower.
- **Kaggle uses the same files:** the notebook (`backend/training/v3/kaggle/viodetect_v3_live_windows.ipynb`, generated by `make_live_notebook.py`) writes these backend files verbatim, which is tested.
- **Library pins** are the laptop's: transformers 4.53.3, decord 0.6.0.
- **The output** is only window features `[W, 16, 768]` plus metadata.
- **Two runs:** a 20-video timing test first, then the full run on 2 shards (resumable).

**After the output is back:**
1. Verify counts, shapes and settings: `python -m inference.fit_live verify`.
2. Recompute 20 random windows on the MX450 and compare the feature cosine and the p difference per window, as in 7.2: `fit_live parity --n 20`. Report, then wait.
3. Fit on the CPU (`fit_live fit`), with scoring by the 7.3 method:
   - each window is scored by the one member that did not train on its video, and p = 1 − p_cal(NormalVideos) with the fast temperature;
   - an anomalous video is caught if at least one of its windows has p ≥ t; t is the highest threshold that catches ≥ 95 % of the anomalous videos;
   - normal videos: flagged windows / windows (per tick), and per hour at 15 s (× 240);
   - for information: incidents per hour with the 60-s cooldown, and two flagged ticks in a row.
   Report, then wait.
4. Only after approval: `fit_live apply` writes `live_threshold.json`.

**Known limits:**
- Two anomalous validation videos (RoadAccidents027, RoadAccidents065) are shorter than 4 s (3.47 s, 3.9 s). The app refuses windows that short, so they have no window and are left out of the fit (806 anomalous videos remain); they are listed in the fit output.
- Validation p comes from a single out-of-fold member, while the app averages 4 members, as in 7.3.
- The browser's own JPEG encoder differs from OpenCV's. The parity check measures only the difference between Kaggle and the laptop; the browser's effect is measured end to end in 9.5.

**Kaggle timing test (2026-12-11, `MODE = "timing"`, one T4):**
- **Result:** 20 videos (10 anomalous, 10 normal), 242 windows, **0 errors**. 0.56 s per window, measured inside the worker (decode, JPEG, features). Wall time 162.8 s, including the model load.
- **Kaggle software vs the laptop:**

  | library | Kaggle | laptop (venv-v3) |
  |---|---|---|
  | python | 3.13 | 3.11 |
  | torch | 2.11.0+cu130 | 2.5.1+cu121 |
  | numpy | 2.1.3 | 1.26.4 |
  | opencv | 4.14.0 | 4.10.0 |
  | transformers | 4.53.3 | 4.53.3 (pinned) |
  | decord | 0.6.0 | 0.6.0 (pinned) |

  - torch, numpy and OpenCV differ. The OpenCV (libjpeg) build matters most, because it encodes and decodes the 320×240 JPEGs.
  - So the parity check reports **JPEG byte differences** next to the feature cosine and the p difference: total JPEG bytes per window, laptop vs Kaggle (`fit_live.parity_summary`, `jpeg` block). Kaggle stores only the total per window, not the bytes themselves.
- **Full-run estimate (2 shards):**
  - 13,399 windows ≈ 6,700 per shard × 0.56–0.67 s (worker time to wall time per window) ≈ **1.0–1.25 h per shard, in parallel**.
  - If the two shards slow each other down on Kaggle's 4 CPU cores (decode and JPEG work on the CPU), allow up to ~2 h.
  - Downloads (~21.5 GB per shard) are fetched ahead while the GPU works, so they should add little.
  - The 11-h cap (`MAX_HOURS`) is far away.

**Kaggle full run (2026-12-10/11, 2 shards on T4 x2), results:**
- **Shards:** 551 + 551 videos and 6,891 + 6,506 = **13,397 windows**. 0 errors, no early stop. Wall time 82 / 76 min, 0.70 / 0.69 s per window.
- **Downloads:** they waited only 24 s / 7 s in total.
- **Unpacking:** both tars were checked before unpacking: every entry was under `live_windows/`, with no `..` paths and no links. They were unpacked into `backend/training/v3/features/live_windows/` (git-ignored).

**Verify (`fit_live verify`): OK.**
- **Videos:** 1,102 of 1,102 present; nothing missing, nothing bad. Model, revision, segment positions and capture settings match the window list.
- **Windows:** 13,397 of the 13,399 planned: 7,401 anomalous and 5,996 normal.
- **Skipped:** the 2 skipped windows are the expected RoadAccidents027 and RoadAccidents065, both shorter than 4 s.
- **Short windows:** 60 windows have fewer than 128 frames, at least 36. They are exactly the remaining 60 videos shorter than 16 s, one window each over the whole video.
- **Other checks:** largest sampling gap 0.108 s, below the 0.125-s bound. No decoded duration differs from the manifest by more than 1 s.

**Parity (`fit_live parity --n 20`, MX450, the only GPU job; `backend/training/v3/logs/p94b_parity.json`):**
- **Sample:** 20 random windows (seed 0), 10 anomalous and 10 normal, each recomputed on the laptop from the local copy of the same video with the same live code.

| check | result |
|---|---|
| feature cosine, min over all 320 segments | **0.99995** (mean 0.999999) |
| \|Δp\| per window (out-of-fold member + temperature) | max **0.00030**, median 0.000016 |
| JPEG bytes per window, laptop vs Kaggle | **20 / 20 identical totals** (max difference 0 bytes) |

- **The library differences did not matter.** Kaggle runs OpenCV 4.14 / torch 2.11 / numpy 2.1 and the laptop 4.10 / 2.5 / 1.26, yet the JPEG totals are identical in every window. The tiny feature differences come from the fp16 GPU arithmetic (T4 vs MX450).
- **Comparison with 7.2** (fast mode, whole videos, Kaggle vs laptop): cosine min 0.99999 and max \|Δp\| 0.00024 there, against 0.99995 and 0.00030 here. Both are the same order, i.e. the Kaggle window features stand in for the app's live path.

**Fit (`fit_live fit`, CPU only, 2026-12-11; `backend/training/v3/logs/p94b_fit.json`). NOT applied: `live_threshold.json` is unchanged, waiting for approval.**
- **Data:** 1,100 videos with windows: 806 anomalous (the 2 short RoadAccidents videos have no window) and 294 normal. Normal videos have 5,996 windows.
- **AUC** (video max p, anomalous vs normal): **0.910**. Whole videos in 7.3: 0.957.

| | t | anomalous caught | normal windows flagged | FA / h at 15 s | incidents / h (60-s cooldown) | 2 in a row / h | normal videos with ≥1 flag |
|---|---|---|---|---|---|---|---|
| target 0.90 | 0.8576 | 726/806 (0.901) | 1,316/5,996 (0.219) | 52.7 | 14.2 | 43.3 | 71/294 |
| **target 0.95** | **0.7136** | **766/806 (0.950)** | **1,985/5,996 (0.331)** | **79.5** | **20.8** | **68.1** | **101/294** |
| target 0.98 | 0.5657 | 790/806 (0.980) | 3,037/5,996 (0.507) | 121.6 | 29.9 | 108.1 | 150/294 |
| current 0.707 | 0.7067 | 766/806 (0.950) | 2,024/5,996 (0.338) | 81.0 | 21.2 | 69.8 | 104/294 |

- **Recall by class at target 0.95:** Abuse 47/48, Arrest 43/44, Arson 41/41, Assault 45/47, Burglary 83/87, Explosion 28/29, Fighting 45/45, RoadAccidents 111/125, Robbery 142/144, Shooting 27/27, Shoplifting 26/29, Stealing 86/95, Vandalism 42/45. All targets are in the fit file.
- **p of normal windows:** median 0.570, 90th percentile 0.972, 99th 0.997, max 0.999, min 0.349.
- **Maximum p per anomalous video:** median 0.995, 10th percentile 0.863.

**The false alarms come from a few scenes, not from noise** (analysis at t = 0.7136):
- **Most normal videos are clean:** 193 of 294 (66%) have no flagged window.
- **A few are flagged almost throughout:** 55 videos have more than half their windows flagged.
- **They carry most of the alarms:** the 10 videos with the most flags hold 64% of all flags. For example, Normal_Videos471 (6,382 s) has 382 of 426 windows flagged, and Normal_Videos530 (3,599 s) all 240 of 240.
- **Long videos dominate the pooled rate:** the 5 longest normal videos have 26% of the windows and 48% of the flags. Counting only normal videos of 10 min or less, the rate is 0.258 per tick (62 per hour).
- **The "2 flagged ticks in a row" rule would hardly help** (68 per hour against 79.5), because the flags come in runs.

**Reading:**
- **Threshold:** the stream-style threshold at 95 % (0.7136) is almost the same as the whole-video fast threshold (0.707).
- **No upward shift overall:** 16-s windows do not push p up for typical videos.
- **Scene-dependent false alarms:** on validation, fast mode flags 13.3 % of normal videos as whole videos (7.3). Per 16-s tick, some normal scenes look anomalous to it almost all the time.

**Applied (2026-12-11, after approval):**
- `fit_live apply` wrote `backend/inference/live_threshold.json`: threshold **0.713649**, `fitted: true`, target recall 0.95.
- Validation numbers stored with it: recall 0.950, 0.331 false alarms per tick, 79.5 per hour at 15 s.
- The app now reports the threshold source as "live windows (validation)".

### Scene bias (live windows, validation)
- **False alarms depend strongly on the scene.** The pooled rate (0.331 flagged normal windows per tick, 79.5 per hour at 15 s) hides that most normal scenes are never flagged and a few are flagged almost all the time. Per normal video (scene), at each threshold:

| | t | pooled flagged / tick | FA / h | normal videos with 0 flagged | < 10 % flagged | 10–50 % | > 50 % flagged | mean / median per-video flag rate |
|---|---|---|---|---|---|---|---|---|
| target 0.90 | 0.8576 | 0.219 | 52.7 | 223/294 (76 %) | 232/294 (79 %) | 23 | 39 (13 %) | 0.143 / 0.000 |
| **target 0.95 (applied)** | **0.7136** | **0.331** | **79.5** | **193/294 (66 %)** | **200/294 (68 %)** | **39** | **55 (19 %)** | **0.210 / 0.000** |
| target 0.98 | 0.5657 | 0.507 | 121.6 | 144/294 (49 %) | 148/294 (50 %) | 37 | 109 (37 %) | 0.375 / 0.087 |
| 0.707 | 0.7067 | 0.338 | 81.0 | 190/294 (65 %) | 198/294 (67 %) | 38 | 58 (20 %) | 0.217 / 0.000 |

("< 10 %" includes the videos with 0 flagged.)

- **Anomalous videos look the same throughout:** at t = 0.7136, **90 % of the windows of anomalous videos are flagged** (6,679 / 7,401), although the event in a UCF-Crime video is usually short.
- **Interpretation:** together with the all-or-nothing behaviour on normal scenes, this suggests the model partly reacts to **scene context** (camera type, place, image quality), not only to the event. This is a known bias of UCF-Crime: anomalous and normal videos often come from different kinds of footage.
- **Consequence for live use:** a camera on a typical scene will rarely alert. A camera on a scene that resembles the anomalous footage can alert at every tick, which the 60-s cooldown limits to one incident a minute.
- **The 9.5 measurement** (webcam and Anomaly_Test scenes) reports per scene as well as pooled.

### Future work (not implemented)
- **Per-camera calibration.** Record a few minutes of footage known to be normal from each camera, then set that camera's threshold, or an offset, so that its normal footage is (almost) never flagged.
  - It needs a design for how much footage is enough and how to keep recall.
  - Validation would need held-out normal and anomalous footage from the same scenes, which UCF-Crime does not provide.
- **8-segment live variant (was step 9.6; skipped 2026-12-18).**
  - Each tick would analyse 8 segments instead of 16, for about 5 s per tick on the MX450 (an estimate, not measured).
  - The live threshold (0.7136) was fitted on 16-s windows only. An 8-segment variant would need its own threshold, refitted on validation videos at 8 segments with the 9.4b method, before any use.

## 9.4 Results (2026-12-11): frontend `/live`
- **Page** (`src/pages/console/LiveCamera.tsx`):
  - **Honest note at the top:** "Live mode is less validated than uploads; false alarms depend strongly on the scene." plus one line on the 16-s window and the scene bias (C, 9.4b).
  - **Tabs:** **Webcam** and **Simulated CCTV feed**. Switching tabs stops the running feed.
  - **Settings:** camera name, validated with the backend's rule; minimum interval 15 s (default) / 10 s / back-to-back; test video, grouped by class, for the simulated feed.
  - **Start / Stop.** The webcam opens only on Start, through the browser's permission prompt (`getUserMedia`, 320×240, no audio).
  - **Tile:** the camera name; "● REC" while capturing, else "○ NOT RECORDING"; "SIMULATED FEED"; on a flagged tick a red border and a CRITICAL tag; "ANALYSING…" while a tick runs.
  - **Ground truth:** the test video's class is shown under the tile for the simulated feed.
  - **Readout:**
    - p and Flagged / Not flagged, with the live threshold and its source: "fitted on 16-s windows of validation videos", or "not yet fitted";
    - the top 3 as "Possible classes (not confirmed)";
    - a link to the new incident, or "within the 60-s cooldown, so no new incident or alert";
    - the busy or paused reason;
    - the buffer: frames, seconds, KB, and the time to the next tick.
  - **p chart:** the last 40 ticks, with the threshold as a dashed line and flagged ticks in red.
  - **Latency, measured only:** last and session median of "newest frame → result" and of server analysis, plus the last tick's decode / features / head breakdown.
- **Capture and scheduling** (`src/hooks/useLiveFeed.ts`, logic in `src/lib/live.ts`):
  - The video is drawn on a 320×240 canvas and encoded as JPEG quality 0.85 at 8 fps, into a 16-s ring buffer in page memory only. Frames are kept in capture order.
  - **A tick starts only when** the previous one has finished, the minimum interval has passed since it started, and the buffer holds a full window (≥ 15.5 s).
  - **Uploads first:** no tick while `status.live.busy` is set.
  - **A 409 or an error** is shown and retried after 3 s; a rejected tick does not count as a tick start.
  - **Simulated feed end:** when the video ends, what is left is analysed once (videos shorter than 16 s), then the feed stops.
  - **Stop and leaving the page** drop the buffer and release the camera.
  - The simulated video is loaded with `crossOrigin="anonymous"` (the backend sends wildcard CORS), so the canvas can export JPEGs.
- **Incident page (decision B):** live incidents show "Simulated feed (a stored test video, not a real camera) · SIM-1" or "Live camera · WEBCAM-1".
- **Nav:** the "UPGRADING" tag is gone. The old placeholder page was removed.
- **Tests:**
  - **Frontend:** `src/test/phase94.test.tsx` (14), covering the buffer, cadence, form, latency, the hook with fake timers (first tick, interval, pause, 409 retry, feed end), the page, and the incident line. `console-shell.test.tsx` was updated. Vitest 130, lint 0 errors, build OK.
  - **Backend:** pytest 203.
- **Not yet done:** a real browser run with the camera, the GPU and incidents. That is 9.5 (database copy, `VIODETECT_ALERTS=0`, measured latency and false alarms).

## 9.5 Real end-to-end on the MX450 (2026-12-11)
**Setup:**
- **Backend:** runs on a copy of the database, with its own upload and snapshot folders under `D:\kiran\.tmp\p95\`, and with `VIODETECT_ALERTS=0`, so no Telegram or e-mail is sent. The live database and folders are not touched.
- **Frontend:** `vite build` + `vite preview` on port 8090.
- **Tick log:** `VIODETECT_LIVE_TICK_LOG=backend/training/v3/logs/p95_ticks.jsonl`, one JSON line per tick with numbers and labels only, never frames (`services/live_service.py`). It records:
  - time, source, kind, test video id, status (ok / busy / refused);
  - p, threshold, flagged, incident;
  - server timings, and capture end → response in ms (the browser and the server share this machine's clock).
- **Interval:** 15 s.

**Simulated-feed videos, chosen before running by a fixed rule** (`inference/live_e2e.py select`, seed 95; `backend/training/v3/logs/p95_selection.json`):
- **Rule:** Anomaly_Test videos on this PC, 60–180 s long; 3 normal, and 3 anomalous from 3 different classes (classes drawn first, then one video each). The list is sorted by id first.
- These test videos are used once, here.

| | video | class | length |
|---|---|---|---|
| normal 1 | Normal_Videos_027_x264 | NormalVideos | 164.1 s |
| normal 2 | Normal_Videos_603_x264 | NormalVideos | 109.2 s |
| normal 3 | Normal_Videos_696_x264 | NormalVideos | 120.8 s |
| anomalous 1 | Assault011_x264 | Assault | 76.3 s |
| anomalous 2 | Explosion010_x264 | Explosion | 83.3 s |
| anomalous 3 | Fighting042_x264 | Fighting | 74.6 s |

**Webcam:** at least 20 ticks of a person sitting or moving normally (a normal scene).

**Analysis** (`inference/live_e2e.py analyse`), on answered ticks only (busy and refused ticks are counted separately):
- latency (median / min / max) of capture end → response and of the server analysis;
- false alarms per tick, pooled (webcam + the 3 normal videos) and per scene;
- for each anomalous video: caught (yes/no), and the first flagged tick and its time into the playback.

### 9.5 Results (runs 2026-12-11 and 2026-12-18)
Tick log `backend/training/v3/logs/p95_ticks.jsonl` (72 ticks); analysis `backend/training/v3/logs/p95_analysis.json` (`inference/live_e2e.py analyse`). Live database SHA-256 was the same before and after (`840b0308…72dd4`). No alert was sent (`VIODETECT_ALERTS=0`).

**Counted:** 63 ticks: 27 webcam + 36 from the 6 selected videos. All were answered: 0 busy, 0 refused.

**Latency (63 ticks):**

| | median | min | max |
|---|---|---|---|
| capture end → response | 11.8 s | 10.4 s | 97.1 s |
| server analysis (total) | 10.5 s | — | 13.9 s |

90% of ticks were answered within 14.5 s. The 3 ticks over 20 s were held in the browser (hidden tab, see below); the server took about 10 s for each.

**False alarms (live threshold 0.7136):**

| scene | ticks | flagged |
|---|---|---|
| CCTV normal: Normal_Videos_027 | 8 | 0 (p 0.50–0.67) |
| CCTV normal: Normal_Videos_603 | 8 | 0 (p 0.45–0.46) |
| CCTV normal: Normal_Videos_696 | 4 | 0 (p 0.50–0.65) |
| **CCTV normals together** | **20** | **0** |
| Webcam (a person sitting or moving normally) | 27 | **27** (p 0.85–0.96; 7 incidents) |

- **The webcam result is domain shift.** A close-up indoor laptop camera is far from the CCTV footage the model was trained and calibrated on. Every webcam tick was above the threshold, so a "2 flagged ticks in a row" rule would not help. Per-camera calibration stays future work (not implemented).
- The pooled rate (webcam + normals: 27/47 = 0.57 per tick, about 138 per hour at 15 s) is therefore entirely the webcam scene. It should not be read as a CCTV false-alarm rate.

**Anomalous videos:** all 3 were caught at tick 1 (window end about 15.5 s into playback).

| video | ticks flagged | p |
|---|---|---|
| Assault011 | 5/5 | 0.78–0.88 |
| Explosion010 | 6/6 | 0.85–0.99 |
| Fighting042 | 5/5 | 0.99+ |

**Frames per tick (full rate: 8 fps × 16 s ≈ 128):**

| source | min | median | max | median fps | ticks ≥ 120 frames |
|---|---|---|---|---|---|
| Webcam | 17 | 53 | 129 | 3.4 | 8 / 27 |
| Selected videos | 32 | 129 | 129 | 8.0 | 33 / 36 |

**Hidden-tab frame drops:**
- When the browser tab was hidden, Chrome throttled the page's timers. Capture fell to about 1 fps: 11 webcam ticks had exactly 17 frames in about 17 s. The page's 5-s status polls also stopped reaching the server.
- Ticks were then delayed or not sent at all:
  - Normal_Videos_696: 72 s with no request of any kind, so only 4 ticks for a 121-s video, and roughly half of it was never analysed (Chrome also pauses muted videos in background tabs).
  - Normal_Videos_027: a 75-s pause, including the 97-s tick.
- In this run the low frame rate changed no decision. Webcam ticks at full rate (p 0.86–0.90) and under 60 frames (p 0.85–0.96) were all flagged, and the degraded normal-video ticks stayed clear.
- In general, though, fast events can fall between frames at 1 fps, and the threshold was fitted on 8-fps windows only. The fix below addresses this.

**Extra videos, played by mistake on 2026-12-11 (reported separately, not counted above):**

| video | ticks | flagged | p |
|---|---|---|---|
| Normal_Videos_003 | 4 | 0 | 0.60–0.63 |
| Assault006 | 3 | 3 | 0.99+ |
| Explosion035 | 2 | 2 | 0.99+ |

**9.5 limitations:**
- Only 6 selected test videos (3 normal, 3 anomalous) and one webcam scene. This is a small sample and an end-to-end check of the live path, not a measurement of accuracy.
- The main evidence for the model remains the validation and test results: the Phase 7.3 evaluation and the 9.4b live-window fit on 1,102 validation videos.

### 9.5 Fix (2026-12-18): hidden tab and degraded buffer (`/live`)
- **Hidden tab:**
  - capture stops and the buffer is dropped;
  - the page shows "Monitoring paused: tab is hidden", and the tab title shows "⏸ Monitoring paused: tab is hidden";
  - when the tab is shown again, a fresh full 16-s window is collected before the next tick.
  - A simulated feed that ends while the tab is hidden sends nothing.
- **Degraded buffer:**
  - no tick is sent from a buffer with fewer than 100 frames per 16 s (`MIN_TICK_FRAMES`). For a shorter window the minimum is pro rata, so a short test video's last window at full rate still counts.
  - The page shows "Low frame rate: N frames in S s (needs at least 100 per 16 s); tick not sent."
- **Readout:** the latency panel shows frames per tick (last, with fps, and median).
- **Tests:** `src/test/phase95.test.tsx` (6). Vitest 136, lint 0 errors, build OK.
- **Browser check OK (2026-12-18)**, on the p95 database copy with `VIODETECT_ALERTS=0`:
  - frames per tick 129 (8.0 fps);
  - with the tab hidden, the tab title showed "⏸ Monitoring paused: tab is hidden";
  - after the tab was shown again, the buffer restarted from 0 and the next tick came after a fresh window;
  - a normal video gave p 0.51, not flagged.
