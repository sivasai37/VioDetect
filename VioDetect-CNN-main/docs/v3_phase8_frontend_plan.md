# VioDetect v3 — Phase 8 plan: dashboard for the v3 backend

Status: 2026-12-06. Approved with these decisions, and **extended by a full redesign** into a CCTV control-room console. The redesign plan and mockup come first; building waits for their approval.

Decisions (2026-12-06):
- default mode **fast**;
- `GET /history/<id>/snapshot` approved;
- snapshots are deleted **only when the user deletes that history row**, with no automatic retention;
- WhatsApp skipped; Telegram is the mobile channel.

**Goal:** the dashboard shows what the v3 backend already returns (`docs/v3_phase7_backend.md`):
- the choice of mode, with a progress bar;
- top-3 with confidence;
- class / group / "uncertain" answers;
- the timeline with its peak;
- the snapshot.

The rest of the frontend keeps working at every step.

## What exists today (read 2026-12-06)

- **Upload:** `pages/Dashboard.tsx` + `hooks/usePrediction.ts` call `POST /predict` and wait (fast mode only). They show the 3 old keys.
- **Webcam:** `components/dashboard/LiveDetection.tsx` + `hooks/useWebcam.ts` post a frame every second. A 503 is only logged to the console.
- **History, Analytics, Settings:** `pages/*.tsx`, `hooks/useHistory.ts`, `hooks/useAnalytics.ts`.
- **Stale v2 texts:**
  - "Model V2 Active" / "ResNet50 V2" (`DashboardLayout.tsx`);
  - "Extracts 30 frames…", "Up to 100MB" (`Dashboard.tsx`; the backend allows 500 MB);
  - "single-frame inference" (`LiveDetection.tsx`);
  - ResNet50 on the landing page.
- **Timestamps:** SQLite UTC values shown as local time.
- **Tests:** vitest + Testing Library are installed; there is one example test.

## Steps (each: build → vitest → manual check in a real browser → commit)

**8.1 API layer + upload flow**
- **Code:** `api/v3Api.ts` (`analyze(file, mode)`, `getJob(id)`, `snapshotUrl(id)`, `getModels()`) and types `V3Result`, `Job`.
- **Hook:** `useAnalysis` submits, then polls `/api/v3/jobs/<id>` (fast every 1 s, accurate every 2 s).
- **Resume:** it keeps the job id in `localStorage`, so a page reload resumes the job.
- **Mode toggle:**
  - **Fast** (~15 s) and **Accurate** (~1.5 min) are shown with the measured times.
  - It also shows "first accurate run also loads the model (~2 min)" when `/api/v3/models` reports it isn't loaded yet.
- **Progress bar** from `stage` / `progress`:
  - stages: waiting in queue (position N) → reading video → analysing frames → deciding → done;
  - elapsed time is shown, and errors are shown as toasts.
- **No cancel button:** the backend has no cancel; noted as a later option.
- **Fallback:** `/predict` stays as it is, for compatibility.

**8.2 Result card**
- **Headline by tier:**
  - **class:** "Robbery · 79%";
  - **group:** "Theft · 79% · likely Robbery or Shoplifting";
  - **uncertain:** "Uncertain", plus the top-3;
  - **fast mode:** "Suspicious activity" or "No crime detected".
  - Fast mode shows its top-3 as "possible classes", without a confident class claim (Phase 5 e).
- **Badge:** Violent / Non-Violent with `p_anomalous` and the threshold in a tooltip.
- **Top-3:** horizontal bars with calibrated probabilities.
- **Wording:** a short line on what the confidence means, e.g. "when accurate mode names a class it was right 93–94% of the time on held-out test videos (Phase 5 e)".

**8.3 Timeline + snapshot**
- **Timeline chart:** a Recharts area chart of the per-segment score over the video's time, with the peak highlighted.
  - It is labelled as a *relative* score, not a probability.
  - Fast mode has 16 points and accurate mode 8.
- **Snapshot:** the image (`/api/v3/jobs/<id>/snapshot`) with its time in the video. Clicking the peak shows it.

**8.4 History + analytics**
- **History columns:** mode and a tier badge. The label column shows the group or "Uncertain" when that was the answer (today it shows the top-1 class).
- **Detail drawer:** top-3 and timeline from `top3_json` / `timeline_json`.
- **Snapshot in history:** needs one **small backend addition**, `GET /history/<id>/snapshot`. It finds the job through `analysis_jobs.detection_id`, so **no schema change** is needed.
- **Local time:** UTC → local display.
- **Analytics:** add a mode split and a tier distribution (`byMode`, `byDecisionTier`).
- **Charts:** check the existing charts in a real browser. Headless Chrome drew empty charts (axes only, `docs/v3_phase7_backend.md` 7.6). Fix them only if the bug is real.

**8.5 Texts, webcam message, settings**
- **Texts:** replace the v2 texts with v3 information, taken from `/api/v3/models` where possible: model names, segments, 500 MB, allowed types. Includes the landing-page ResNet50 mentions.
- **Webcam panel:** on 503, show "Live mode is being upgraded — upload a video instead" and disable *Start* until the rolling-buffer live mode exists.
- **Settings:** explain the alert rules:
  - fast mode alerts as "Suspicious activity" at its validated threshold;
  - accurate mode alerts on class/group answers at the slider threshold;
  - "uncertain" never alerts;
  - 60 s cooldown per source.

## Tests

- **vitest:**
  - `useAnalysis` with a mocked `fetch`: polling, resume, error;
  - the result card for each tier;
  - the timeline peak;
  - UTC → local time.
- **Manual checklist in a real browser**, for each step:
  - upload fast and accurate, page reload during a job;
  - history drawer, analytics;
  - webcam message, settings save.
- **Backend:** runs with `VIODETECT_ALERTS=0` and a database copy during these checks.

## Decisions for you

1. Make accurate mode the default when the user picks nothing? I propose **fast** as the default, with accurate one click away.
2. The `GET /history/<id>/snapshot` backend addition in 8.4: OK?
3. Snapshots are kept indefinitely in `backend/snapshots/`, and deleting a history row doesn't delete its snapshot. Do you want a retention rule (e.g. 30 days), or snapshots deleted with their history row? This would be an exception to the no-deletes rule, so it's your call.
