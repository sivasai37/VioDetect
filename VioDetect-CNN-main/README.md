# VioDetect

VioDetect is an **AI violence and crime detection system** for surveillance video. A **PyTorch / SigLIP2 backend (v3)** classifies uploaded videos into **14 UCF-Crime classes**. It decides violent vs non-violent, and marks *when* in the video the incident peaks. A **React + Vite + Tailwind + shadcn/ui** control-room console (dark and light theme) shows a monitoring wall, each incident with its timeline and snapshot, an incident log, an operations dashboard and the alert settings.

> v3 replaced the original TensorFlow ResNet50 frame classifier (still in `backend/model/` and `services/{model,prediction}_service.py`, no longer used). Design, evaluation and numbers: `docs/v3_*.md`, `docs/v3_phase7_backend.md` for the backend.

## Screenshots

Placeholders: add PNGs to `docs/screenshots/` (see the README there) and link them here.

| Monitoring Wall | Incident Detail |
|---|---|
| `docs/screenshots/wall-dark.png` | `docs/screenshots/incident-dark.png` |
| `docs/screenshots/wall-light.png` | `docs/screenshots/incident-light.png` |

---

## Features

- **Two analysis modes** for uploaded videos

  | mode | model | answer | time per video (GeForce MX450, measured) |
  |---|---|---|---|
  | **fast** (default, `/predict`) | SigLIP2-B/16 vision tower + text-initialised attention-MIL head, 16 segments | top-3 classes + violent/non-violent. A violent video is reported as **"Suspicious activity"** with no class claim. | ~11–13 s |
  | **accurate** (`/api/v3/analyze`, `mode=accurate`) | SigLIP2-so400m/14-384 vision tower + attention-MIL head, 8 segments | calibrated **three-tier answer**: a class when confident, else a group (Theft / Violence / Fire), else **"Uncertain"** + top-3 | ~80–95 s (first use also loads the model) |

- **14 classes:** `Abuse`, `Arrest`, `Arson`, `Assault`, `Burglary`, `Explosion`, `Fighting`, `NormalVideos`, `RoadAccidents`, `Robbery`, `Shooting`, `Shoplifting`, `Stealing`, `Vandalism`.
- **Held-out results** (UCF-Crime Anomaly_Test, 290 videos; thresholds chosen on validation only):
  - **fast:** catches 92% of crimes at 10% false alarms on normal videos.
  - **accurate:** catches 94% at 7% false alarms.
  - Full tables: `docs/v3_phase7_backend.md` §7.3.
- **Timeline:** a per-segment anomaly score with the peak moment, plus a JPEG snapshot of the peak segment.
- **Background jobs:** one analysis runs at a time (a laptop GPU), with queue position, stage and progress for each upload.
- **History & analytics:** every analysis is saved in SQLite: label, confidence, mode, decision tier, top-3, timeline.
- **Alerts:** email and Telegram, with label, confidence, mode, peak time, filename, timestamp and the snapshot attached.
  - 60 s cooldown per source.
  - **fast** alerts as "Suspicious activity"; **accurate** alerts on confident class/group answers; every other CRITICAL result (below the slider, "Normal" while flagged, or a flagged "Uncertain") alerts as "Suspicious activity (most likely <top class>, p%)". Every CRITICAL video sends an alert (60 s cooldown per source).
- **Live Camera** (`/live`, Phase 9): a webcam or a simulated CCTV feed (a stored UCF-Crime test video).
  - The browser keeps the last 16 s (8 fps, 320×240 JPEG) and sends it for analysis every 15 s (10 s or back-to-back as a page setting). Fast mode only.
  - It uses its own live threshold, 0.7136, fitted on validation windows. Uploads come first: live pauses while an upload runs or waits.
  - A flagged tick stores its 16-s clip as an incident: at most one incident and alert per camera per 60 s. Simulated-feed alerts say "[SIMULATED]".
  - The old single-frame `/predict-frame` still answers `503`.

**Known limits.**
- Fighting, Assault, Abuse and Shooting have only 50 training videos each in UCF-Crime, and their exact class is often wrong. They are usually still flagged as violent, or returned as the Violence group / "Uncertain".
- Footage unlike UCF-Crime (other cameras, resolution, scenes) was only spot-checked with a few internet clips: some real incidents were flagged, and a singing video was a false alarm in both modes. There is no measured false-alarm rate for such footage. See "Out-of-domain testing" in `docs/v3_phase8_frontend_plan.md`.
- **Live mode is less validated than uploads, and its false alarms depend strongly on the scene.** On 16-s windows of validation videos, at the live threshold 0.7136 (95 % of anomalous videos caught):
  - 66 % of normal videos were never flagged, and 19 % were flagged in more than half their windows; pooled, that is 79.5 false alarms per hour at a 15-s tick.
  - 90 % of the windows of anomalous videos were flagged, although the events are short.
  - This suggests the model partly reacts to scene context, a known UCF-Crime bias. See "Scene bias" in `docs/v3_phase9_live_plan.md`.

---

## Tech Stack

### Backend

- Python 3.11, Flask 3 + Flask-CORS
- PyTorch 2.5 (CUDA 12.1), Hugging Face Transformers 4.53
- SigLIP2 vision towers (`google/siglip2-base-patch16-224`, `google/siglip2-so400m-patch14-384`, pinned revisions)
- decord / OpenCV for video decoding, SQLite for history

### Frontend

- React 18, Vite, TypeScript
- Tailwind CSS, shadcn/ui components
- React Router, TanStack React Query
- Vitest + Testing Library (`npm test`)

---

## Project Structure

```text
backend/
  app.py                    Flask app factory (v3), run with venv-v3
  config.py                 settings (env-overridable)
  inference/                v3 inference: model bundles, heads, video -> features, thresholds, parity check
  services/                 v3_engine (analysis), job_service (queue), history, analytics, notifications
  routes/                   /predict, /predict-frame, /history, /analytics, /settings, /api/v3/*
  database/                 SQLite schema + additive v3 migration (backup first)
  model/v3/{fast,accurate}/ model bundles (built locally, git-ignored)
  training/v3/              v3 data, feature extraction, head training, tests
  requirements-v3.txt
src/                        React console (pages/console, components/console, hooks, lib, api)
docs/                       v3 design, results and backend docs
```

---

## Getting Started

### Prerequisites

- **Python 3.11** and, for reasonable speed, an NVIDIA GPU with ≥ 2 GB memory (driver ≥ 525.60). CPU works but is much slower.
- **Node.js 18+**
- About 7 GB of disk for model weights and caches. The scripts keep caches and temp files on `D:` (`training/v3/common/env.py`); change `VIODETECT_CACHE_ROOT` / `VIODETECT_TMP_DIR` on other machines.

---

## Backend Setup (Flask + PyTorch, v3)

From `backend/` (Windows PowerShell):

```powershell
py -3.11 -m venv venv-v3
venv-v3\Scripts\python -m pip install -r requirements-v3.txt --extra-index-url https://download.pytorch.org/whl/cu121
```

**Model weights**
- The backend never downloads at run time.
- Download the two pinned SigLIP2 checkpoints once, into the Hugging Face cache:

```powershell
venv-v3\Scripts\python -c "import sys; sys.path.insert(0,'.'); from training.v3.common.env import setup_env; setup_env(); from huggingface_hub import snapshot_download as d; d('google/siglip2-base-patch16-224', revision='75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2', allow_patterns=['*.json','model.safetensors']); d('google/siglip2-so400m-patch14-384', revision='e8e487298228002f3d8a82e0cd5c8ea9c567f57f', allow_patterns=['*.json','model.safetensors'])"
```

- On first load, the backend derives a vision-only fp16 copy of each checkpoint (`inference/vision_weights.py`). The copy has bit-identical weights and keeps loading within ~1–2 GB of memory.

**Getting UCF-Crime and building the model bundles (from scratch)**

The repository has no videos, features or trained heads. To rebuild them:

1. **Videos.** `training/v3/data/download_ucf_crime.py` downloads the UCF-Crime videos from the Hugging Face dataset `mteb/ucf-crime` into `training/v3/data/raw/` (git-ignored) and writes the manifest. Check the dataset's terms first.
   ```powershell
   venv-v3\Scripts\python training\v3\data\download_ucf_crime.py --dry-run
   venv-v3\Scripts\python training\v3\data\download_ucf_crime.py
   ```
2. **Features.** Frame features are extracted on a Kaggle GPU with the notebooks in `training/v3/kaggle/` (SigLIP2-B for fast mode, SigLIP2-so400m for accurate mode). Step-by-step: `docs/v3_kaggle_guide.md`. Unpack the resulting `.tar` files into `training/v3/features/` (git-ignored).
3. **Train the app heads** (final protocol, 4-member ensembles) into `training/v3/runs/` (git-ignored):
   ```powershell
   venv-v3\Scripts\python -m training.v3.head.train_head --config training/v3/head/configs/final/app_fast_t2_siglip.yaml --exp-name app_fast_t2_siglip
   venv-v3\Scripts\python -m training.v3.head.train_head --config training/v3/head/configs/final/app_q2_mil_so400m.yaml --exp-name app_q2_mil_so400m
   ```
4. **Calibrate and choose the thresholds** on validation only: `training/v3/head/calibrate.py` (`docs/v3_phase5_results.md`), then `venv-v3\Scripts\python -m inference.fit_binary` (`docs/v3_phase7_backend.md`, 7.3).
5. **Build the bundles** the backend serves (next item).

**Model bundles**
- The trained heads, calibration and thresholds come from the training runs (`training/v3/runs/`, not in git).
- Build them with:

```powershell
venv-v3\Scripts\python -m inference.make_bundles
```

**Run**

```powershell
venv-v3\Scripts\python app.py
```

- The server listens on `http://localhost:5000`.
- Fast mode loads at start-up (1–2 min, including a GPU warm-up). Accurate mode loads on its first use.
- On start the database is migrated if needed: 8 nullable columns and an `analysis_jobs` table are added, after copying `database.db` to `database.db.bak-<time>`.

**Environment variables** (secrets only here, never in code or the database)

| variable | purpose |
|---|---|
| `SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_SERVER` (default smtp.gmail.com), `SMTP_PORT` (587) | email alerts. For Gmail, use an *app password*. |
| `TELEGRAM_BOT_TOKEN` | Telegram alerts |
| `VIODETECT_ALERTS=0` | run without sending any alert (tests, demos) |
| `VIODETECT_DB_PATH`, `VIODETECT_UPLOAD_DIR`, `VIODETECT_SNAPSHOT_DIR` | use another database / upload / snapshot folder |
| `VIODETECT_MAX_UPLOAD_MB` (500), `VIODETECT_ALERT_COOLDOWN_S` (60), `VIODETECT_DEVICE` (`cuda`) | limits and device |
| `VIODETECT_ACCURATE_IDLE_MIN` (10) | unload accurate mode after this many minutes without an accurate job, to free ~830 MB of GPU memory; `0` = never |

The alert receiver address, Telegram chat id, channels and confidence threshold are set on the console's **Alert Configuration** page.

**Tests:** `venv-v3\Scripts\python -m pytest training\v3\tests` runs on CPU, with fake models and senders, on temporary databases.

### Backend Endpoints

| route | purpose |
|---|---|
| `GET /` | health check |
| `POST /predict` | multipart `file`. Runs **fast** mode and waits for it. Returns `{"Primary Prediction", "Detected Category", "Confidence Score", "v3": {...full answer...}, "job_id"}`. |
| `POST /api/v3/analyze` | multipart `file` + `mode` (`fast` \| `accurate`) → `202 {job_id, position_in_queue, poll}` |
| `GET /api/v3/jobs/<id>` | `status` (queued / running / done / failed), `stage`, `progress`, `result` |
| `GET /api/v3/jobs/<id>/snapshot` | JPEG of the peak segment |
| `GET /api/v3/models` | loaded modes, thresholds, GPU memory, upload rules |
| `POST /api/v3/live/analyze` | one live tick: multipart `frames` (JPEG) + `timestamps` (JSON ms) + `source` + `kind` (`webcam` \| `sim`) [+ `sim_video_id`] → p, threshold, flagged, top-3, timings, incident; `409` while uploads run or wait |
| `GET /api/v3/live/sim/videos`, `GET /api/v3/live/sim/videos/<id>` | Anomaly_Test videos on this PC for the simulated feed, and their MP4 |
| `POST /predict-frame` | `503 {"error": "Live mode is being upgraded"}` (old single-frame endpoint, replaced by `/api/v3/live/analyze`) |
| `GET/DELETE /history`, `GET/DELETE /history/<id>` | analysis history (v3 rows include mode, tier, top-3, timeline) |
| `GET /analytics` | dashboard statistics (+ `byMode`, `byDecisionTier`) |
| `GET/POST /settings` | alert channels, receiver, threshold |

**Uploads:**
- Allowed types: `.mp4 .avi .mov .mkv .webm .m4v .mpg .mpeg .wmv` (else 415).
- Size limit: ≤ 500 MB (else 413).
- A file that can't be decoded returns 400.

**Answer (`v3` / `result`):**
- `decision` (`tier`: class / group / uncertain / top3_only, `label`, `confidence`)
- `top3`, `groups`
- `binary` (`p_anomalous`, `violent`, `threshold`)
- `timeline` (per-segment `score`, `t_start`, `t_end`), `peak`, `snapshot`
- `video` (`duration_s`, `fps`), `timing_s`

Field meanings: `docs/v3_phase7_backend.md`.

---

## Frontend Setup (React + Vite)

From the project root:

```bash
npm install
npm run dev
```

- Open the URL printed in the terminal (`vite.config.ts` uses port 8080).
- If the dev server hangs on this machine, use `npm run build` then `npx vite preview` instead.
- The frontend calls the backend at `http://127.0.0.1:5000`; set `VITE_API_URL` to change that.

---

## Using the Console

1. Start the backend (`venv-v3\Scripts\python app.py` in `backend/`) and wait for "setup complete".
2. Start the frontend and open the console. The status bar shows the loaded modes, GPU memory, the queue and the alert channels.
3. **Analyze Footage:** drop a video, choose **fast** (about 13 s on the MX450) or **accurate** (about 1.5 min), and follow the progress.
4. **Monitoring Wall:** one tile per analysed video, CRITICAL / REVIEW / CLEAR. Click a tile for the **Incident Detail** page: player, anomaly timeline with peak, answer, top-3, snapshot, print, JSON export and delete.
5. **Incident Log** (search and filters), **Operations Dashboard** (counts and measured times, all computed from the records) and **Alert Configuration** (Telegram, e-mail, browser).
6. **Live Camera** (`/live`): a webcam or a simulated CCTV feed, with the honest note "Live mode is less validated than uploads; false alarms depend strongly on the scene." The page shows the p per tick, the incident link, and the measured latency.
7. **About** (`/about`): what the models do, measured numbers and known limits.

Old URLs `/dashboard`, `/history`, `/analytics` and `/settings` redirect to the console pages.

**Limits:** the models learned from UCF-Crime CCTV only. Internet clips can be flagged wrongly (a singing video was flagged in both modes); see "Out-of-domain testing" in `docs/v3_phase8_frontend_plan.md`. Thresholds stay as chosen on validation. Design and decisions: `docs/v3_phase8_frontend_plan.md`.

---

## Future Improvements

- Optional WhatsApp alerts via Twilio, after a sandbox trial.
- Per-camera calibration of the live threshold on a few minutes of footage known to be normal (see `docs/v3_phase9_live_plan.md`, Future work).

---

## License

The **code** in this repository is released under the **MIT License** (see `LICENSE` at the repository root).

The **UCF-Crime** videos and the **SigLIP2** model weights are not part of this repository and keep their own licences and terms of use; check them before you download or use them. Trained heads and features derived from UCF-Crime are not included.

Please comply with local laws and organizational policies when deploying surveillance systems. Snapshots and uploads may show people: store and share them accordingly.
