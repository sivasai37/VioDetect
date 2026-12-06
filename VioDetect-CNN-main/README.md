# VioDetect

VioDetect is an **AI violence and crime detection system** for surveillance video. A **PyTorch / SigLIP2 backend (v3)** classifies uploaded videos into **14 UCF-Crime classes**. It decides violent vs non-violent, and marks *when* in the video the incident peaks. A **React + Vite + Tailwind + shadcn/ui** dashboard shows the results, the history and the analytics.

> v3 replaced the original TensorFlow ResNet50 frame classifier (still in `backend/model/` and `services/{model,prediction}_service.py`, no longer used). Design, evaluation and numbers: `docs/v3_*.md`, `docs/v3_phase7_backend.md` for the backend.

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
- **Live webcam mode** is being rebuilt for the v3 video models (rolling buffer). Until then `/predict-frame` answers `503 "Live mode is being upgraded"`.

**Known limits.**
- Fighting, Assault, Abuse and Shooting have only 50 training videos each in UCF-Crime, and their exact class is often wrong. They are usually still flagged as violent, or returned as the Violence group / "Uncertain".
- Results on footage unlike UCF-Crime (different cameras, resolution, scenes) have not been measured.

---

## Tech Stack

### Backend

- Python 3.11, Flask 3 + Flask-CORS
- PyTorch 2.5 (CUDA 12.1), Hugging Face Transformers 4.53
- SigLIP2 vision towers (`google/siglip2-base-patch16-224`, `google/siglip2-so400m-patch14-384`, pinned revisions)
- decord / OpenCV for video decoding, SQLite for history

### Frontend

- React 18, Vite, TypeScript
- Tailwind CSS, shadcn/ui components, lucide-react icons
- React Router, TanStack React Query, Recharts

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
src/                        React dashboard (pages, components, hooks, api)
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

The alert receiver address, Telegram chat id, channels and confidence threshold are set in the dashboard's **Settings** page.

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
| `POST /predict-frame` | `503 {"error": "Live mode is being upgraded"}` (until the v3 live mode) |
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
- The frontend calls the backend at `http://127.0.0.1:5000`; set `VITE_API_URL` to change that.

---

## Using the Dashboard

1. Start the backend (`venv-v3\Scripts\python app.py` in `backend/`) and wait for "setup complete".
2. Start the frontend (`npm run dev`) and open the **Dashboard**.
3. **Upload Video Analysis:**
   - Drop or select a video; the analysis runs in **fast** mode (about 10–20 s).
   - The result shows **Violent / Non-Violent**, the category ("Suspicious activity" or "NormalVideos" in fast mode) and the confidence.
   - Accurate mode, top-3, the timeline and the snapshot are available through `/api/v3/*`. They arrive in the dashboard with the Phase 8 frontend update.
4. **History**, **Analytics** and **Settings** work as before; v3 analyses appear in history and analytics.
5. **Live webcam:** temporarily unavailable. The panel's requests return 503, and the dashboard keeps working.

---

## Design & UX

- Dark background (`#0f172a`) with neon cyan accents (`#22d3ee`), glass cards and glow rings.
- **Landing:** Hero, About, Features, How It Works, Crime Types, Tech Stack.
- **Dashboard:** upload card, live detection panel, recent detections, metrics.

---

## Future Improvements

- Phase 8 dashboard: mode choice, progress bar, top-3 with confidence, group / "uncertain" answers, timeline with peak, snapshot.
- v3 live mode with a rolling buffer.
- Optional WhatsApp alerts via Twilio, after a sandbox trial.

---

## License

This project is provided for **research and educational purposes**.
Please ensure compliance with local laws and organizational policies when deploying surveillance systems. Snapshots and uploads may show people: store and share them accordingly.

The UCF-Crime videos and the SigLIP2 models are subject to their own licences.
