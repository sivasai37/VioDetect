# VioDetect v3 — Phase 8: control-room console for the v3 backend

**Status (2026-12-06):** the 7-page mockup is approved with fixes. 8.1–8.4 are built.
- Mockup canvas: https://claude.ai/artifact/H8nqKTSgMupwDHqQwMDsan

## Decisions

**Earlier decisions (2026-12-06):**
- default mode **fast**;
- `GET /history/<id>/snapshot` approved;
- WhatsApp skipped; Telegram is the mobile channel.

**Mockup review (2026-12-06):**
- **Look:** look and colours approved. Dark CCTV control room, monospace timestamps, camera-style overlays; severity red / amber / green.
- **Pages:** split into pages that share one status bar and one left nav:
  - Monitoring Wall `/`
  - Analyze Footage `/analyze`
  - Incident Detail `/incidents/:id`
  - Incident Log `/log`
  - Operations Dashboard `/ops`
  - Alert Configuration `/alerts`
  - Live Camera `/live` (placeholder)
- **Uploads:** uploaded videos stay on D: until the user deletes that history row. The video and the snapshot are deleted **together**, with no automatic retention. Delete asks for confirmation first.
- **Severity:**
  - **CRITICAL** = flagged violent;
  - **REVIEW** = not flagged, but a crime class ranks first;
  - **CLEAR** = otherwise.
- **Legacy rows:** the 39 legacy CNN rows are hidden from the Wall and feed, and shown in the Incident Log tagged LEGACY.
- **Ground truth:** "Ground truth (test set)" appears only when the stored file is a known UCF-Crime test video.
- **Honesty:** real data only. Every dashboard number is computed in code, never typed by hand.
  - **Fast median:** report it over the runs after the warm-up fix (exclude the 47.8 s pre-warm-up run). Done in 8.2.
  - **Thresholds:** shown per mode from the bundle manifests (fast 0.7067 → 0.71, accurate 0.7530 → 0.75; checked 2026-12-06).
  - **Detection rates:** the "92% caught at 10% false alarms" (fast) and "94% at 7%" (accurate) texts come from `docs/v3_phase7_backend.md` §7.3, Anomaly_Test.
    - fast: 129/140 caught, 15/150 false alarms;
    - accurate: 131/140 caught, 10/150 false alarms.
    - They are *not* in phase5_results. The code stores the counts and cites that doc (`src/lib/console.ts`).
- **After 8.2:** run 2 normal UCF test videos on a DB copy (`VIODETECT_ALERTS=0`) to show real CLEAR tiles. Ask before touching the live DB.

## Steps (each: vitest + pytest → commit → browser checklist, then wait)

**8.1 Foundations and backend (done, a87b912)**
- **Backend:**
  - **Uploads kept:** a successfully analysed upload stays in `<UPLOAD_DIR>/<job_id>/`.
  - **Delete:** `DELETE /history/<id>` (and clear-all) deletes the row, its video and its snapshot, and unlinks the job. Unlinking matters because clearing all history resets ids.
  - **New endpoints:**
    - `GET /history/<id>/video` (Range requests, so the player can seek);
    - `GET /history/<id>/snapshot`;
    - `GET /api/v3/status`: models + per-mode thresholds from the manifests even before loading, GPU, queue counts, and alert channels as yes/no only (never values);
    - `GET /api/v3/jobs`.
  - **History rows** now carry:
    - `severity` and `legacy`;
    - `timestamp_utc` (SQLite stores UTC);
    - `top3`, `timeline`, `video_url`, `snapshot_url`.
  - **Ground truth** (`GET /history/<id>`): matched by file name **and** sha256 against the test rows of `training/v3/data/manifest.csv`. 50 Normal_Videos names exist in two collections, so a name alone isn't enough.
  - No schema change.
- **Frontend:**
  - **Look:** console palette (`cc-*` Tailwind colours), JetBrains Mono.
  - **Shell:** `ConsoleLayout` with the status bar and nav; routes for the 7 pages.
  - **Old URLs:** `/dashboard`, `/history`, `/analytics` and `/settings` redirect to the new pages. The old pages stay reachable under `/classic/*` until their replacement lands. The landing page moves to `/about`.
  - **Code:** API client `api/consoleApi.ts`; hooks `useSystemStatus`, `useIncidents`, `useIncident`, `useRecentJobs`, and `useAnalysisJob` (upload, poll, resume after a reload via `localStorage`).
  - **Live Camera:** its placeholder page is done.

**8.2 Monitoring Wall + Analyze Footage (done, b398cde)**
- **Monitoring Wall `/`:**
  - Up to 6 tiles of the newest v3 incidents. Each tile shows the real peak snapshot, or "no snapshot"; SRC id, PEAK time and local time; a severity tag and border; the answer, confidence, file and mode.
  - An incident feed with the 15 newest, a severity legend, and a queue box (running job with progress, waiting count, last 5 jobs).
  - Legacy rows are hidden. With no v3 rows the page says so.
- **Analyze Footage `/analyze`:**
  - **Upload:** drop zone or file picker, checked against the server's allowed types and 500 MB.
  - **Mode cards** (FAST is the default):
    - each card shows its own threshold from `/api/v3/status`;
    - test-set rates computed from counts;
    - measured times from **`GET /api/v3/timing`**.
  - **Progress:** steps QUEUED (#position) → READING VIDEO → ANALYSING FRAMES → DECIDING, with a progress bar and elapsed time. It resumes after a reload. On failure it shows the error and an "Analyze another video" button. When the job is done, the incident page opens.
  - **Interim incident page:** in 8.2 the incident page shows only a short summary: snapshot, answer, top-3 and ground truth.
- **Measured times** (`backend/services/timing_service.py`; computed from the records, never typed):
  - **warm runs:** give the median;
  - **cold runs:** shown apart. A cold run either loaded the model during the job, or is a fast run from before the warm-up fix (cut-off 2026-12-06 13:55 UTC, between the 47.8 s and 11.3 s runs; §7.5);
  - **unknown runs:** accurate runs from before 8.2, when model loading wasn't recorded. They are counted, but not in the median.
- **Model load per job:** since 8.2 the engine records whether a job loaded its model, in `<upload>/<job_id>/_job.json`. The file is deleted with the video.
- **Corrected fast median:** on the Phase 7 copies, the warm fast runs are 11.255 / 14.704 / 15.774 s, so the median is **14.7 s (3 runs)**. The mockup's 15.3 s was wrong.

**8.3 Incident Detail (done, 7d5a701)**
- **Page `/incidents/:id`:**
  - **Player:** the stored video with CCTV overlays: SRC · file, ▶ PLAYBACK time / length, ANALYSED time · mode. There is a "Jump to peak" button.
  - **Timeline:** bars are coloured relative to the video's peak, and clicking a bar seeks the video there. The peak is outlined.
  - **Report card:**
    - a tier heading, the answer and its confidence;
    - group members for a group answer;
    - "Flagged violent / crime: p = … (threshold …)", using the threshold recorded with the job, else the mode's threshold from the manifest;
    - ground truth, only for a known test video.
  - **Top-3:** fast mode labels it **"Possible classes (not confirmed)"**.
  - **Facts:** snapshot with its peak time; mode/segments, video length/fps, processing time ("incl. model load" when recorded), model.
  - **Actions:** Print (status bar, nav and video hidden; light paper), Export JSON (the incident as served, plus `exported_at`).
  - **Delete:** a **confirmation dialog** says it deletes the record, the stored video and the snapshot on D:, and that this cannot be undone. Afterwards the Wall opens, with a toast giving the number of files removed.
  - **Legacy rows:** "No stored video: legacy CNN record", tagged LEGACY.
- **Answer details:** since 8.3 the job record `_job.json` also keeps p_anomalous with its threshold, plus the decision, groups, peak, video, snapshot time and model, and `GET /history/<id>` returns them as `details`. Rows analysed before 8.3 show "not recorded".
- **Wording (decision 2026-12-06):** an uncertain answer reads **"Uncertain · most likely <top-1> (<p>%)"** everywhere: wall tile, feed, incident page and alerts. It is never "Uncertain 38%".
- **Alert rule change (decision 2026-12-06):** in accurate mode, a video **flagged violent** (binary p ≥ 0.75) with tier "uncertain" now **alerts**, as "Suspicious activity (type uncertain — most likely <top-1>, p%)". The slider does not apply. Not flagged → no alert.
  - **Code:** `alert_for` in `services/v3_engine.py`; alert text "Flagged violent: p = 0.99 (threshold 0.75)" for flag-based alerts (fast and uncertain).
  - **Trigger:** `videoplayback_7.mp4` (#60, accurate, uncertain, Shooting 38% first, flagged Violent) had sent **no** alert under the old rule. The same applies to #59.
  - **Rules text:** `src/lib/alertRules.ts`, for the Alert Configuration page in 8.4. README and `v3_phase7_backend.md` are updated.
  - **Remaining CRITICAL-without-alert cases**, for the user to decide:
    - (a) an accurate class/group answer below the slider while the slider is set above the class threshold (~0.65);
    - (b) an accurate class answer "NormalVideos" while the binary flag fires;
    - the 60 s cooldown also suppresses repeats by design.

**8.4 Incident Log + Operations Dashboard + Alert Configuration (done)**
- **Alert rule (decision 2026-12-06): every CRITICAL video sends an alert.** The 60 s cooldown per source stays.
  - **Fast:** flagged → "Suspicious activity" (unchanged).
  - **Accurate:**
    - a class/group answer with confidence ≥ the slider → that label;
    - **any other CRITICAL result** (class/group below the slider, "NormalVideos" while the flag fires, or uncertain while flagged) → **"Suspicious activity (most likely <top-1>, p%)"**;
    - not CRITICAL → no alert.
  - **Implementation:**
    - `alert_for` gives a named answer a `fallback`; `notification_service` switches to it below the slider instead of skipping.
    - The flag line reads "Flagged violent: p = … (threshold …)", or "Violence flag: p = … (threshold …, not reached)" when the video is CRITICAL through its class alone.
    - An exhaustive test checks CRITICAL ⇔ alert over tiers × flag × labels.
  - **Wording:** this replaces 8.3's "type uncertain — …".
- **Incident Log `/log`:**
  - **Filters:** severity, mode (incl. Legacy), answer type, from/to (local days, inclusive), search (file, answer, classes), and "Clear filters".
  - **Table:** LEGACY tag, local times, 25 rows per page. A row or its id opens the incident page.
  - Uncertain rows show "Uncertain · most likely …" with no separate percentage.
- **Operations Dashboard `/ops`:**
  - **Tiles:** records, CRITICAL, and typical time per mode (warm median; cold and unrecorded runs listed apart).
  - **Bars:** severity, records per local day (with v3 share), v3 by mode, by answer type, and top-1 class.
  - Every panel has a table view. All numbers come from `src/lib/log.ts` `dashboardCounts` or `/api/v3/timing`.
  - The charts are plain HTML bars (single series, no Recharts), so the earlier headless empty-chart problem doesn't apply.
- **Alert Configuration `/alerts`:**
  - **Channel table:** on/off switches; destination set, credentials and will-send shown as yes/no only, with the reason when it won't send.
  - **Settings:** email receiver and chat id; the slider (with a note that below it a CRITICAL result still alerts); the cooldown, read-only.
  - **Rules** in plain words, from `src/lib/alertRules.ts`, with live thresholds. Save posts to `/settings`.
  - **Browser notifications:** they now work in the console. Each **new** CRITICAL v3 incident triggers one while a console page is open, the Browser channel is on and the browser allows it. There is an "allow" link to grant permission.

**8.5 Cleanup**
- Remove `/classic/*` and the old pages.
- Rewrite the landing page, with no ResNet50/V2 texts, and sweep out stale texts.
- Accessibility pass.

## Live section (plan only, after 8.5)
- **L1 Webcam rolling buffer:** the browser sends about 2 frames a second. The backend keeps the last ~16 s and runs fast mode about every 5 s on that window. On detection the tile turns red and an alert is sent.
- **L2 Simulated CCTV feed:** a chosen stored video plays as a tile labelled **SIMULATED FEED** with a REC overlay, and is analysed as it plays. On detection the tile flashes red, an incident is created, and the Telegram alert is sent (with the cooldown).
- **Latency:** the time from frame to alert is measured on the MX450 before any number is shown. Fast mode takes about 10 s per analysis, so a 5 s step may need 8 segments instead of 16; to be checked.
