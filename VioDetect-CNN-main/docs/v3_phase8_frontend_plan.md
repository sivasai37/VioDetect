# VioDetect v3 — Phase 8: control-room console for the v3 backend

**Status (2026-12-06):** the 7-page mockup is approved with fixes. 8.1 is built.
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
  - **Fast median:** report it over the runs after the warm-up fix (exclude the 47.8 s pre-warm-up run).
  - **Thresholds:** shown per mode from the bundle manifests (fast 0.7067 → 0.71, accurate 0.7530 → 0.75; checked 2026-12-06).
  - **Detection rates:** the "92% caught at 10% false alarms" (fast) and "94% at 7%" (accurate) texts come from `docs/v3_phase7_backend.md` §7.3, Anomaly_Test.
    - fast: 129/140 caught, 15/150 false alarms;
    - accurate: 131/140 caught, 10/150 false alarms.
    - They are *not* in phase5_results. The code stores the counts and cites that doc (`src/lib/console.ts`).
- **After 8.2:** run 2 normal UCF test videos on a DB copy (`VIODETECT_ALERTS=0`) to show real CLEAR tiles. Ask before touching the live DB.

## Steps (each: vitest + pytest → commit → browser checklist, then wait)

**8.1 Foundations and backend (done)**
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

**8.2 Monitoring Wall + Analyze Footage**
- **Monitoring Wall:** tiles with real snapshots, the incident feed (no legacy rows), and the queue box.
- **Analyze Footage:**
  - upload, with FAST / ACCURATE cards (times computed from stored `processing_s`; test-set rates from counts);
  - stage progress and resume after a reload;
  - the incident page opens when the job is done.

**8.3 Incident Detail**
- **Player:** CCTV overlays; the timeline seeks when a segment is clicked; the peak is marked.
- **Report card:** report, top-3, snapshot, and ground truth (only for known test videos).
- **Actions:** Print layout, Export JSON, and Delete with a confirmation dialog (the dialog says it deletes the video and snapshot).

**8.4 Incident Log + Operations Dashboard + Alert Configuration**
- **Incident Log:** filters for severity, mode, answer type, date and search; LEGACY tag; local times; paging.
- **Operations Dashboard:** charts from real data only, with numbers computed in code.
- **Alert Configuration:** channel yes/no table, destinations, threshold, cooldown, and the rules in plain words.

**8.5 Cleanup**
- Remove `/classic/*` and the old pages.
- Rewrite the landing page, with no ResNet50/V2 texts, and sweep out stale texts.
- Accessibility pass.

## Live section (plan only, after 8.5)
- **L1 Webcam rolling buffer:** the browser sends about 2 frames a second. The backend keeps the last ~16 s and runs fast mode about every 5 s on that window. On detection the tile turns red and an alert is sent.
- **L2 Simulated CCTV feed:** a chosen stored video plays as a tile labelled **SIMULATED FEED** with a REC overlay, and is analysed as it plays. On detection the tile flashes red, an incident is created, and the Telegram alert is sent (with the cooldown).
- **Latency:** the time from frame to alert is measured on the MX450 before any number is shown. Fast mode takes about 10 s per analysis, so a 5 s step may need 8 segments instead of 16; to be checked.
