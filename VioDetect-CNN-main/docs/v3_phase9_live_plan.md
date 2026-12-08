# Phase 9: Live Camera (`/live`), plan

Status: approved 2026-12-08, with the decisions below. Steps 9.1–9.5 (9.6 optional). Each step: tests, commit, short report, then wait.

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
8. **(C) Validation caveat:** live windows (16 s) differ from the full-video setting the threshold was fitted on (validation, whole videos, 16 of 32 segments over the whole video). **Live results are less validated than upload results.** The page and the docs say so.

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
- **9.5 Real end-to-end on the MX450:**
  - database copy and `VIODETECT_ALERTS=0`;
  - measured latency (at least 20 ticks per source);
  - false alarms (A);
  - docs, README, browser checklist.
- **9.6 (optional):** an 8-segment live variant (about 5 s per tick, estimate), with the threshold refitted on validation at 8 segments. Decided after 9.5.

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
