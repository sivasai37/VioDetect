# VioDetect v3 — Phase 8: control-room console for the v3 backend

**Status (2026-12-06):** the 7-page mockup is approved with fixes. 8.1–8.4 are built.
- Mockup canvas: a private design canvas (not public); this document records every decision taken from it.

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

**8.5 Fixes from the 8.3 + 8.4 browser check, cleanup (done)**
- **Fixes (user's browser check, 2026-12-07):**
  1. **Player overlay:** "ANALYSED … · MODE" moved from the bottom (over the native controls and time) to the top-left, under the file name.
  2. **Player width:** the box no longer uses `aspect-[4/3]` + `max-h` (that shrank its width and left an empty strip on the right). It is full panel width with a fixed height, and the video is centred (`object-contain`).
  3. **Print:** the video box is replaced by the peak snapshot (with its time). Report, top-3, timeline and facts stay. The small report thumbnail is hidden in print so the image isn't printed twice. Page set to A4 with 10 mm margins; sections don't split.
  4. **Timeline labels:** under 20 s, times have one decimal ("1.3 s"); a label that would repeat the previous one is left blank. The peak always shows its time with ▲. `timelineLabels` in `src/lib/incident.ts`.
  5. **Ops tiles:** a value in words ("no warm run yet") uses a smaller text font; numbers keep the large mono font.
  6. **Codec the browser can't play:** on a video `error`, or metadata with no picture (`videoWidth` 0, e.g. HEVC in Chrome), the box shows the snapshot and "This video format can't play in the browser — snapshot and timeline only". Seeking is turned off.
- **Cleanup:**
  - `/classic/*` routes removed. Removed: old pages (Dashboard, History, Analytics, Settings, Index, NotFound) and their components (landing, layout, dashboard, analytics, ThemeToggle, NavLink, glass-card), plus `usePrediction`, `useHistory`, `useAnalytics`, `useNotification`, `useWebcam`, `api/predictionApi`, `constants`, `App.css`, unused CSS utilities and old types.
  - Lint: 10 errors → 0. 6 were in removed files. Fixed: 2 empty interfaces in shadcn ui, the `require()` in `tailwind.config.ts`, and eslint now skips `backend/` (it was linting the Python venvs).
- **`/about`:** now a console page (`src/pages/console/About.tsx`). It holds only measured numbers from `docs/v3_phase7_backend.md` and `docs/v3_phase5_results.md`: times, thresholds, Anomaly_Test AUC / recall / false alarms, calibrated answers, and limits (domain shift, weak classes). No ResNet50 / V2 texts. README, `index.html` meta and the README console section were updated.
- **Accessibility:**
  - Load errors use `role="alert"` and loading lines `role="status"`.
  - `#5C6E7E` text (contrast 3.1–3.8:1) was replaced by `cc-faint` (4.6–5.0:1).
  - Every page was checked in tests for: one h1, the skip link, alt text on images, and names on buttons.
- **Tests:** `src/test/phase85.test.tsx`.

**8.5 GPU memory (item 7): measured, then plan A built (go 2026-12-08)**

Run 2026-12-07 21:13–21:33 (`backend/inference/gpu_memory_check.py`, output `training/v3/logs/p85_gpu_memory.json`). MX450, 2,048 MB. Video: `Normal_Videos_003_x264.mp4`. No database. The frontend tests and build were running on the CPU at the same time, so the **load times are inflated**; the memory numbers are not affected.

| state | torch allocated | torch reserved | status bar "GPU" (`mem_get_info`, whole card) | nvidia-smi |
|---|---|---|---|---|
| nothing loaded | – | – | – | 0 MB |
| fast loaded | 197 MB | 300 MB | 1,683 MB | 1,268 MB |
| after a fast analysis (peak 291 MB) | 197 | 226 | 1,609 | 1,194 |
| fast + accurate loaded | 1,029 | 1,302 | **2,048 (full)** | 1,916 |
| after an accurate analysis (peak 1,233 MB) | 1,029 | 1,050 | 2,048 | 1,502 |
| **accurate unloaded** (del + gc + `empty_cache`) | **197** | 226 | **1,609** | **710** |
| accurate loaded again | 1,029 | 1,302 | 2,048 | 1,850 |

- The models themselves take **197 MB (fast)** and **832 MB (accurate)**. The rest of the status-bar number is the CUDA runtime and libraries (cuDNN/cuBLAS), not the models. That is why the bar reads 2,048 / 2,048 with both loaded.
- **Unloading accurate works:** torch goes back to 197 MB, the status bar to 1,609 MB and nvidia-smi to 710 MB.
- Having both loaded did not slow fast mode on this run (14.1 s with accurate loaded vs 15.6 s alone, one run each).
- **Cost of unloading:** the next accurate job loads the model again. That took 30.5 s on an idle machine (7.2) and 113–142 s here, while the CPU was busy.

**Options considered** (A chosen by the user on 2026-12-08, with the status-bar text):
- **A (recommended), idle unload:**
  - After the last accurate job, a timer unloads accurate mode after **N minutes idle**: default 10, env `VIODETECT_ACCURATE_IDLE_MIN`, 0 = never.
  - It never unloads while an accurate job is running or queued. It unloads under the engine lock, between jobs of the single worker.
  - Fast stays loaded: it is only 197 MB, and unloading it would make every upload wait.
  - The status bar shows "ACCURATE: unloaded (idle) · next run loads it first". Analyze Footage warns that the first accurate run is slower. Ops already counts such runs as "incl. model load".
- **B, unload after every accurate job:** frees memory soonest, but every accurate run pays the load.
- **C, manual "Unload accurate" button:** `POST /api/v3/models/accurate/unload`, refused while a job runs. Can be added to A.
- **Also:** the status bar should show the model memory beside the card total, e.g. "models 1,029 MB · GPU 2,048 / 2,048 MB", so a full card isn't mistaken for a leak.

**Built (plan A):**
- `Config.ACCURATE_IDLE_MIN`: env `VIODETECT_ACCURATE_IDLE_MIN`, default 10, 0 = never.
- `V3Engine`:
  - `process` records when each mode was last used;
  - `unload_idle()` unloads accurate (del + gc + `empty_cache`) once it has been unused for N minutes;
  - `unload(mode)` does the work; fast is never unloaded;
  - the next accurate job loads the model again and is recorded as cold ("incl. model load"), as before.
- `JobQueue(on_idle=engine.unload_idle)`:
  - the single worker wakes every 30 s when no job is queued and calls the hook;
  - it skips the hook when a job is pending;
  - it holds the queue lock during the hook, so no job can be queued while it unloads;
  - jobs and the unload run on the same thread, so an unload can never overlap a job.
- `/api/v3/status`:
  - `gpu.models_mb` (torch allocations) beside `used_mb` / `total_mb` (whole card);
  - for accurate: `idle_unload_min`, `unload_in_s` while loaded, `unloaded_at` after an idle unload.
- **Console:**
  - The status bar reads "models X MB · GPU Y / 2,048 MB".
  - The accurate badge reads "ACCURATE loaded · idle unload in N min", or "ACCURATE unloaded (idle) · next run loads it first".
  - Analyze Footage's accurate card warns that the next run loads the model again.
- **Tests:** `backend/training/v3/tests/test_phase85_gpu.py` (fake clock and models, no GPU) and `src/test/gpu-idle.test.tsx`.

**8.6 UI polish + dark/light theme (approved mockup 2026-12-08, canvas page "8.6 polish + theme")**
- **Status bar:** one row of chips (Online · Fast ● | Accurate ○ · GPU card total · Queue · Alerts n ✓ n ⚠ · System details ▾ · clock · sun/moon). Thresholds, model memory and channel reasons are in tooltips and the System details panel (Escape or a click outside closes it).
- **Spacing and type:** base 14 px, nothing under 12 px; spacing scale 4/8/12/16/20/24; pages `p-6`, panels 20 px apart with 16–20 px padding; sentence-case section headings (no monospace capitals).
- **Wall:** tiles at least 300 px wide (2 per row on a laptop), 16:9 snapshot; feed panel ~400 px, entries wrap over three lines instead of being cut off; 10 feed entries.
- **Incident:** file name on its own line under the title; report column at least 420 px; facts grouped Analysis / Video / Timing beside the snapshot; the timeline has its own heading and the Jump to peak button.
- **Theme:** every console colour is a CSS variable (`src/index.css`, Tailwind `cc-*`). Dark is the default; the toggle sets `html.light` and saves `viodetect_theme` in localStorage. Light shades keep the red / amber / green hues and pass WCAG AA (checked in tests). Video and snapshots keep a dark frame in both themes. Print always uses the light values.
- **Fixes from the 8.5 check:**
  1. A video that is not flagged gets neutral timeline bars and "Highest segment (video not flagged)" instead of a red PEAK.
  2. Fast mode, not flagged, reads "Not flagged · p = 0.49 (threshold 0.71)" (wall: "Not flagged · p = 0.49"), not "Not flagged 51%".
  3. The top-3 track prints light grey (it was a hard-coded dark colour).
  4. About: "many alerts will be false alarms, so every alert needs an operator check (not measured)".
  5. This doc: the flag p is stored in each job's `_job.json` (out-of-domain section).
- **Tests:** `src/test/phase86.test.tsx`.

## Out-of-domain testing (2026-12-06/07)

The user ran their own videos from the internet through the console (live database, rows read read-only on 2026-12-07). These clips aren't from UCF-Crime: different cameras, resolution, editing and subjects.

| row | file (content, from the user) | mode | stored answer | top-3 | length | processing |
|---|---|---|---|---|---|---|
| SRC-0055 | videoplayback_6.mp4 (WHAS11 news dash-cam road accident) | fast | Violent, p 0.98 | Explosion 32%, RoadAccidents 19%, Robbery 10% | 16.8 s | 16.2 s |
| SRC-0058 | videoplayback.mp4 (fire / fireworks explosion) | fast | Violent, p 1.00 | Explosion 72%, Arson 12%, Vandalism 4% | 8.1 s | 10.7 s |
| SRC-0059 | videoplayback_6.mp4 (road accident, as above) | accurate | Violent · Uncertain, most likely Explosion 27% | Explosion 27%, RoadAccidents 26%, Arrest 20% | 16.8 s | 197.6 s |
| SRC-0061 | videoplayback_2.mp4 (explosion, dust cloud) | fast | Violent, p 0.94 | Explosion 67%, Arson 7%, NormalVideos 6% | 4.9 s | 18.4 s |
| SRC-0062 | videoplayback_1.mp4 (police fight in a crowd) | fast | Violent, p 0.98 | RoadAccidents 23%, Fighting 22%, Arrest 11% | 12.6 s | 11.1 s |
| SRC-0063 | video_2026-12-07_20-50-06.mp4 (singing) | fast | flagged, p 0.72 vs threshold 0.707 (as read in the console; its job folder was deleted with the row) | – | – | job 20:52:11–20:52:26 |
| SRC-0064 | video_2026-12-07_20-50-06.mp4 (singing) | accurate | Violent · Uncertain, most likely Shooting 31% (flag p 0.884 vs 0.753, from its `_job.json`) | Shooting 31%, Assault 17%, Explosion 17% | 35.9 s | 209.4 s |

- **Correctly flagged:** fire/fireworks explosion (58), dust-cloud explosion (61), police fight (62), and the dash-cam road accident (55 fast, 59 accurate). They were flagged, but the class picked was not always right:
  - The road accident is ranked Explosion first in both modes, with RoadAccidents second (19% fast, 26% accurate).
  - The police fight is ranked RoadAccidents 23% just above Fighting 22%.
  - Accurate mode answered "uncertain" for the road accident, so it made no wrong class claim.
- **Gun range** (`videoplayback_7.mp4`, rows 56/57 and 60, deleted by the user): the stored answer is gone. Before the delete, this doc recorded (8.3) that row #60 was accurate, uncertain, Shooting 38% first, flagged Violent. The fast result was not recorded.
- **Cyberabad traffic police road video** (`videoplayback_5.mp4`, fast, deleted by the user): the result was not recorded.
- **False alarm:** the singing video was flagged in both modes:
  - fast p 0.72, just over 0.707;
  - accurate p 0.88, uncertain, "most likely Shooting 31%".
- **Data notes:**
  - SRC-0063 was deleted by the user after the test (confirmed 2026-12-08); its job record remains with `detection_id` cleared.
  - The flag p isn't a `detections` column, but it is stored: each job writes `_job.json` next to its kept upload (`<UPLOAD_DIR>/<job id>/_job.json`), with `binary.p_anomalous` and the threshold. SRC-0064's file gives p 0.884 (model load 109.3 s of 209.5 s). SRC-0063's folder was deleted with its row, so its p (0.72) is the value read in the console. (Corrected 2026-12-08; this line first said the p was kept in memory only.)
  - Rows 56, 57 and 60 were deleted by the user and aren't listed.

**Why (domain shift):**
- The models learned "normal" from UCF-Crime's NormalVideos: mostly fixed, low-resolution CCTV of streets, shops and rooms.
- A close-up, edited music video with stage lights and fast cuts looks like none of that. Anything unlike that "normal" pushes `p_anomalous` up.
- Then the class head picks the nearest crime class it knows, here Shooting / Explosion, likely from flashes and fast motion.
- The same shift helps on the true crimes above (they are unusual too), so those flags are partly "this isn't normal CCTV" and not only "this is a crime".
- The measured false-alarm rates (10.0% fast, 6.7% accurate) hold for UCF-Crime-like footage only. On other footage they can be much higher.

**Thresholds stay as chosen on validation** (fast 0.707, accurate 0.753, recall 0.95; 7.3). They are not tuned on these demo videos. Tuning on a handful of hand-picked clips would overfit to them and make the reported test numbers meaningless. The About page states this limit.

## Live section (plan only, after 8.5)
- **L1 Webcam rolling buffer:** the browser sends about 2 frames a second. The backend keeps the last ~16 s and runs fast mode about every 5 s on that window. On detection the tile turns red and an alert is sent.
- **L2 Simulated CCTV feed:** a chosen stored video plays as a tile labelled **SIMULATED FEED** with a REC overlay, and is analysed as it plays. On detection the tile flashes red, an incident is created, and the Telegram alert is sent (with the cooldown).
- **Latency:** the time from frame to alert is measured on the MX450 before any number is shown. Fast mode takes about 10 s per analysis, so a 5 s step may need 8 segments instead of 16; to be checked.
