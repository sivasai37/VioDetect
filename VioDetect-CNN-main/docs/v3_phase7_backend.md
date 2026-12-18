# VioDetect v3 — Phase 7: Flask backend for the v3 models

Status: 2026-12-06, **Phase 7 complete** (7.1–7.6). The plan and decisions are in `v3_phase7_plan.md`. Setup and start command: `README.md`. Each step below was added when it was finished and tested.

## 7.1 Model bundles + inference core

**Code**
- `backend/inference/bundles.py`: bundle layout, mode definitions, manifest reading and sha256 checks.
- `backend/inference/make_bundles.py`: builds the bundles from the run folders. It copies files (never moves them) and refuses to overwrite without `--force`; with `--force` the old bundle goes to `model/v3/_old/`.
- `backend/inference/heads.py`: `HeadEnsemble` (predict + answer).
- `training/v3/head/model.py`: `build_model(..., text=)` lets the app pass the text embeddings stored in the bundle.

**Bundles** (`backend/model/v3/<mode>/`, git-ignored; rebuild with `python -m inference.make_bundles` from `backend/`)

| mode | source run | backbone (feature contract) | segments used | temperature | decision |
|---|---|---|---|---|---|
| fast | `app_fast_t2_siglip/final`, 4 members + text embeddings | `google/siglip2-base-patch16-224@75de2d55…` | 16 of 32 (positions 1, 3, …, 31) | 1.185 | top-3 only |
| accurate | `app_q2_mil_so400m/final`, 4 members | `google/siglip2-so400m-patch14-384@e8e48729…` | 8 of 32 (positions 2, 6, …, 30) | 0.878 | three-tier at 0.80: τ_class 0.646, τ_group 0.629 |

- Each manifest records the source run, git commit, segment positions, temperature, thresholds and the sha256 of every file. A bundle whose files don't match is refused at load time.
- `binary_threshold` is still empty. It gets fitted on validation in 7.3.

**The answer**
- `HeadEnsemble.answer()` applies the temperature and decision rule with the *same* functions as the offline calibration (`calibrate.apply_temperature` and `calibrate.decide`).
- It returns: decision tier and label, calibrated top-3, group probabilities, `p_anomalous`, the MIL top-k anomaly score, and a per-segment timeline in seconds, from the video's segment bounds.

**Exact-reproduction test** (`training/v3/tests/test_phase7_bundles.py`): CPU only, on the cached features of the 290 Anomaly_Test videos, both modes.

| check | fast | accurate |
|---|---|---|
| probabilities vs `predictions_<k>seg.csv` (stored to 4 decimals) | max abs diff 5.0e-5 | max abs diff 5.0e-5 |
| top-1 class vs CSV | 290 / 290 | 290 / 290 |
| vs `train_head.predict` on the run folder's own checkpoints (probs, anomaly, segment scores, attention) | ≤ 1e-6 | ≤ 1e-6 |
| temperature + thresholds reproduce the calibration report's Anomaly_Test block | – (top-3 only) | identical |
| `answer()` tier/label = `calibrate.decide` | top3_only for all | identical for all 290 |
| tampered member file | refused (sha256) | – |

All 59 v3 tests pass, including the earlier phases.

## 7.2 Video → features parity and real MX450 times

**Code**
- `backend/inference/video_features.py`: `SiglipVisionEncoder` loads the **vision tower only** (`SiglipVisionModel`), fp16 on CUDA, at the revision pinned in the bundle's feature contract; any other revision is refused. `extract_segments()` reuses the training sampling, decoding and preprocessing code (`training/v3/extract`) and decodes only the bundle's segment positions.
- `backend/inference/parity_check.py`: the run below.

**so400m weights:** `google/siglip2-so400m-patch14-384@e8e48729…`. Only `model.safetensors` (4,544,143,072 bytes) and the two configs were downloaded, into `D:\kiran\.cache\huggingface` (53 min). The sha256 `9f4f4a49…` equals the Hugging Face LFS hash for that revision. Loaded as a vision tower: 428 M parameters in fp16; the text tower is never loaded.

**Run:** 2026-12-06 17:53–18:33, as a hidden scheduled task, one GPU job. NVIDIA GeForce MX450, torch 2.5.1+cu121. 20 Anomaly_Test videos (one per class, then random, seed 0), 18–485 s long, 320×240. Each mode had one untimed warm-up video. Raw output: `training/v3/logs/p72_parity.json`.

| | fast (t2, SigLIP2-B, 16 seg) | accurate (q2, so400m, 8 seg) |
|---|---|---|
| sampling (num_frames, fps, segment bounds) = Kaggle | 20 / 20 | 20 / 20 |
| cosine, local vs Kaggle segment embeddings (min over all segments) | 0.99999 | 1.0000 (rounded) |
| top-1 class, local vs Kaggle features | 20 / 20 | 20 / 20 |
| decision (tier + label), local vs Kaggle | 20 / 20 | 20 / 20 |
| max abs difference in ensemble probabilities | 0.00024 | 0.00041 |
| max abs difference in p_anomalous | 0.00016 | 0.00031 |
| model load (once, from the D: cache) | 10.9 s | 30.5 s |
| peak GPU memory | 291 MB | 1,189 MB |
| **time per video: median (min–max)** | **12.9 s (10.4–18.8)** | **94.2 s (67.8–95.8)** |
| of which decode | 3.1 s (0.8–7.0) | 1.2 s (0.5–3.6) |
| of which encode | 9.7 s (9.6–10.0) | 92.4 s (65.7–94.1) |
| of which heads | 0.03 s | 0.03 s |

- **Parity holds.** Features computed from the raw video on the laptop equal the Kaggle features to fp16 precision, and every answer is the same.
- **Time hardly depends on video length.** A fixed number of frames is encoded: 64 for fast, 32 at 384 px for accurate. Only decoding grows with length.
- The accurate encode time varied between 66 and 94 s for the same amount of work (32 images). GPU clocks weren't logged, so the cause is not established; the laptop's power or thermal state is the likely one.
- These measured times replace the earlier estimates: fast ~10 s → **~13 s**, accurate ~1.7 min → **~1.5 min**.

Tests: `training/v3/tests/test_phase7_video.py` runs on CPU. It checks that sampling equals the Kaggle features and that cosine is > 0.999 on 2 segments of one video, and that a wrong revision is refused.

```
python -m inference.parity_check --n 20 --modes fast,accurate --device cuda --out training\v3\logs\p72_parity.json
```

## 7.3 Violent / non-violent threshold (validation only)

**Score:** `p_anomalous` = 1 − calibrated p(NormalVideos), the same number the app computes. Here "violent" means *any* of the 13 crime classes, matching the old app's "Violent" label.

**Validation:** the final protocol's out-of-fold predictions: 1,102 videos (808 anomalous, 294 Normal). Each is scored by the one ensemble member that did not train on it, at the mode's segment count and with the bundle's temperature. The temperature and the class/group thresholds were fitted on this same validation. An operating point "recall r" is the highest threshold whose validation recall is ≥ r. Code: `backend/inference/fit_binary.py`; results: `<run>/final/binary_<k>seg.json`.

| mode | val AUC | recall target | threshold | val recall | **val false-alarm rate** (Normal flagged) | val precision | Fighting / Assault / Abuse / Shooting caught (val) |
|---|---|---|---|---|---|---|---|
| fast (t2, 16 seg) | 0.957 | 0.90 | 0.860 | 0.901 | 9.2% | 0.964 | 43/45, 44/47, 47/48, 26/27 |
| | | **0.95** | **0.707** | 0.950 | **13.3%** | 0.952 | 43/45, 46/47, 48/48, 26/27 |
| | | 0.98 | 0.525 | 0.980 | 30.6% | 0.898 | 44/45, 47/47, 48/48, 27/27 |
| accurate (q2, 8 seg) | 0.976 | 0.90 | 0.883 | 0.901 | 5.4% | 0.978 | 44/45, 44/47, 44/48, 24/27 |
| | | **0.95** | **0.753** | 0.950 | **10.2%** | 0.962 | 44/45, 46/47, 47/48, 26/27 |
| | | 0.98 | 0.523 | 0.980 | 21.1% | 0.927 | 45/45, 47/47, 48/48, 27/27 |

**Chosen: recall 0.95 for both modes.** The choice was made on validation, preferring to catch crimes over avoiding false alarms.
- 0.90 → 0.95 catches 5 more crimes in 100 for +4–5 points of false alarms.
- 0.95 → 0.98 adds 3 more in 100 but **doubles** the false alarms (fast 13% → 31%, accurate 10% → 21%).

The choice is fixed in `inference/bundles.py` (`binary_target`) and written into each bundle's manifest (`binary_threshold`). The bundles were rebuilt; the previous ones are in `model/v3/_old/`.

**Anomaly_Test, scored once after the choice** (290 videos: 140 anomalous, 150 Normal; ensemble probabilities as served by the app):

| mode | AUC | threshold | recall | false-alarm rate | precision | flagged |
|---|---|---|---|---|---|---|
| fast | 0.966 | 0.707 | **0.921** (129/140) | **10.0%** (15/150) | 0.896 | 144 |
| accurate | 0.985 | 0.753 | **0.936** (131/140) | **6.7%** (10/150) | 0.929 | 141 |

Recall per class on Anomaly_Test (fast / accurate):
- Abuse 2/2 / 2/2, Arrest 5/5 / 5/5, Arson 9/9 / 8/9, Assault 3/3 / 3/3, Burglary 13/13 / 13/13
- Explosion 17/21 / 21/21, Fighting 5/5 / 5/5, RoadAccidents 22/23 / 21/23, Robbery 4/5 / 4/5
- Shooting 21/23 / 22/23, Shoplifting 18/21 / 17/21, Stealing 5/5 / 5/5, Vandalism 5/5 / 5/5

- **Test recall is slightly below the 0.95 target** (0.92 / 0.94), and the false-alarm rate is slightly lower than on validation. That is the direction expected: the app averages 4 members, which softens probabilities compared with the single-member validation scores.
- **Shooting is detected as "something is wrong"** (21–22 of 23), even though its *class* is rarely right (Phase 5). The binary answer and the "Suspicious activity" alert are therefore useful for it.
- **Precision depends on how common crimes are.** Validation is 73% anomalous and Anomaly_Test 48%, while real CCTV is mostly normal. With the same false-alarm rate, real-world precision will be much lower. The rate to quote is the **false-alarm rate**: about 1 in 10 normal videos for fast mode, and about 1 in 15 for accurate mode.

Use in the app (plan §3–4): `binary.violent` = `p_anomalous ≥ threshold`. Fast mode alerts on it as **"Suspicious activity"**, with no class claim.

```
python -m inference.fit_binary            # validation operating points
python -m inference.fit_binary --test     # Anomaly_Test, once, at MODES[...]["binary_target"]
python -m inference.make_bundles --force  # writes the threshold into the bundles
```

## 7.4 Job queue + DB migration

**Migration** (`backend/database/database.py`, `migrate_v3`, called by `init_db` at start-up). This is the schema approved on 2026-12-06 (plan §4):
- `detections` gets 8 nullable columns: `mode`, `model_version`, `decision_tier`, `group_label`, `top3_json`, `timeline_json`, `duration_s`, `processing_s`.
- A new table, `analysis_jobs`, holds the jobs.
- Before any change the database file is **copied** to `database.db.bak-<YYYYmmdd-HHMMSS>` (git-ignored via `*.db.bak-*`).
- All changes run in one transaction; the row count is checked, and on any error the transaction is rolled back.
- The migration is idempotent: an already-migrated database is left untouched, and no new backup is made.

**Applied to the live `backend/database.db` on 2026-12-06 19:13.**
- Backup: `database.db.bak-20261206-191305` (16 KB; the original file, 39 rows).
- Afterwards: all 39 rows identical in every old column, the new columns NULL (= legacy CNN rows), `settings` unchanged, `PRAGMA integrity_check` = ok.

**History** (`services/history_service.py`): `save_detection(...)` keeps its signature and accepts the new columns as optional keyword fields. Unknown fields are refused. Reading the new columns in `/history` and `/analytics` comes in 7.5.

**Job queue** (`services/job_service.py`, `JobQueue`)
- **Submit:** `submit()` saves the upload under `Config.UPLOAD_DIR` (`D:\kiran\.tmp\uploads\<job_id>\`), inserts a `queued` row and returns the job id at once.
- **One worker thread, FIFO:** never more than one analysis, so never more than one GPU job. Status goes `queued` → `running` (stage + progress) → `done` | `failed`.
- **On success:** the result becomes a detections row.
  - Legacy columns: `detected_category` holds the **top-1 class**; the tier and group go in the new columns.
  - The temporary upload is removed, as the old `/predict` did.
  - An `on_done` hook runs; alerts are wired to it in 7.5, and an alert failure never fails the analysis.
- **On failure:** the error is stored on the job, and the upload is moved to `_failed/`.
- **On start-up:** jobs a previous process left `queued`/`running` are marked `failed` ("server restarted…"), and their uploads are moved to `_crashed/`. Nothing is deleted.
- **Results:** `get(job_id)` returns the job row, the queue position and, when done, the result. The full answer is kept in memory; after a restart a partial result is rebuilt from the detections row.
- **Settings:** `Config.MAX_UPLOAD_MB` = 500 and `Config.V3_DEVICE` (enforced in 7.5).

**Tests** (`training/v3/tests/test_phase7_jobs.py`, copies in tmp only, fake processor, no GPU):
- Migration of a copy of the live DB: byte-identical backup, all rows unchanged, idempotent.
- Old-style and new-style inserts both work.
- Happy path; failure path.
- Three jobs: peak concurrency 1, FIFO order.
- Restart recovery; result rebuilt from the DB.

## 7.5 Routes, engine, alerts

**Run (v3 environment, from `backend/`):** `venv-v3\Scripts\python app.py`.
- TensorFlow is no longer imported. The old CNN files stay in `model/` and in `services/{model,prediction}_service.py`, unused.
- The dev server runs without the reloader, so the models are never loaded twice.

**Engine** (`services/v3_engine.py`, `V3Engine`)
- **Fast mode** loads at start-up. **Accurate mode** loads on first use and then stays loaded.
- Each load ends with a **warm-up pass** at the real batch shapes. Without it the first real job paid the GPU's first-call cost: the first fast job took 47.8 s, with 44 s spent in features; after the fix it took 11.3 s.
- After every job the PyTorch cache is released (`empty_cache`), and so400m encodes 8 images per batch (SigLIP2-B: 16).
- Only the job-queue worker calls the engine, so there is one GPU job at a time.

**Endpoints**

| route | behaviour |
|---|---|
| `POST /api/v3/analyze` | multipart `file` + `mode` (`fast` default \| `accurate`) → **202** `{job_id, status, position_in_queue, poll}` |
| `GET /api/v3/jobs/<id>` | `{status, stage, progress, error, detection_id, position_in_queue, result}`; 404 for unknown ids |
| `GET /api/v3/models` | loaded modes, model, segments, binary threshold, load/warm-up time, GPU memory, upload rules, measured time per video |
| `POST /predict` | **fast mode** through the same queue, waits for it and returns the old 3 keys + `v3` (full answer) + `job_id`; 400 for unreadable videos, 504 + `job_id` after 30 min |
| `POST /predict-frame` | **503** `{"error": "Live mode is being upgraded", ...}`. The frontend already catches non-OK responses here: it logs them and the webcam loop continues. |
| `/history`, `/history/<id>` | rows now include the 8 v3 columns (`null` for old CNN rows) |
| `/analytics` | adds `byMode` (old rows = `legacy_cnn`) and `byDecisionTier` |

**Upload rules**
- `.mp4 .avi .mov .mkv .webm .m4v .mpg .mpeg .wmv` are accepted. Anything else gets **415**, which lists the allowed types.
- The limit is **500 MB** (`MAX_CONTENT_LENGTH`) → **413** JSON.
- A file with an allowed extension that can't be decoded fails its job with "Could not read this video file" (400 on `/predict`).

**Old response keys** (`legacy`, read by the current frontend)

| mode | answer | Primary Prediction | Detected Category | Confidence Score |
|---|---|---|---|---|
| fast | p_anomalous ≥ 0.707 | Violent | **Suspicious activity** | p_anomalous |
| fast | otherwise | Non-Violent | NormalVideos | 1 − p_anomalous |
| accurate | class or group tier | Violent if p_anomalous ≥ 0.753 **or** the label isn't NormalVideos | class or group name | calibrated confidence |
| accurate | uncertain | from p_anomalous | **Uncertain** | top-1 probability |

The `detections` row always stores the **top-1 class** in `detected_category`, so analytics by category stays meaningful; the tier and group are in the new columns.

**Alerts** (`v3_engine.alert_for`, run after the detection row is saved)
- **fast:** `binary.violent` → "Suspicious activity". The gate is the validated threshold (0.707), not the settings threshold.
- **accurate:** a class or group answer other than NormalVideos → that label. The settings `confidence_threshold` applies to its calibrated confidence.
- **"uncertain" never alerts.** *Changed 2026-12-06 in Phase 8.3:* a flagged uncertain answer (binary p ≥ the accurate threshold) now alerts, and since 8.4 **every CRITICAL video alerts**: accurate results that are CRITICAL but not a class/group at or above the slider alert as "Suspicious activity (most likely <top-1>, p%)" (`docs/v3_phase8_frontend_plan.md`).
- `VIODETECT_ALERTS=0` turns alert sending off, e.g. for tests on real videos. `VIODETECT_DB_PATH` and `VIODETECT_UPLOAD_DIR` point the server at another database or upload folder.

**Tests** (`training/v3/tests/test_phase7_api.py`, Flask test client, fake engine, tmp DB)
- No TensorFlow import.
- `/predict` returns the old format plus `v3` and saves the history row.
- Full accurate job lifecycle; 404 for unknown jobs.
- 400 / 415 / 413; `/predict-frame` 503.
- An unreadable video gives 400; old rows still list.
- Alert rules and the old response keys.
- The full v3 suite passes: **85 tests**.

**Real uploads through the HTTP API** (2026-12-06, port 5055)
- Run on a **copy** of `database.db`, with `VIODETECT_ALERTS=0`. The live settings have email alerts on, and no email was sent. The live DB is unchanged: 39 rows, 0 jobs.
- Both videos are from Anomaly_Test, so this is an integration check, not a new evaluation.

| | `POST /predict` (fast), Fighting033 (36.8 s) | `POST /api/v3/analyze` mode=accurate, Robbery102 (60.9 s) |
|---|---|---|
| old keys | Violent / Suspicious activity / 0.99 | Violent / **Stealing** / 0.66 |
| v3 answer | top3_only: Abuse 0.25, Arrest 0.23, Fighting 0.13; p_anomalous 0.987 | class tier **Stealing** 0.66 (wrong class, right group: Theft); p_anomalous 0.994 |
| timeline peak | 35.7–36.8 s | 41.9–43.8 s |
| server time | 47.8 s first job before the warm-up fix; **11.3 s** after it | 207 s on first use = so400m load + warm-up 110 s + features 93 s; **~95 s** once loaded |

**GPU memory (MX450, 2,048 MiB)**
- Fast mode only, after start-up: 197 MB allocated by PyTorch.
- Both modes loaded: 1,029 MB allocated.
- PyTorch's peak allocation during an accurate job: **1,232 MB** (1,389 MB before the batch-8 and empty-cache changes). Cache held after a job: 1,062 MB (before: 1,668 MB).
- nvidia-smi (1 s samples) peaked at **1,916 MiB** in all three runs, before and after the change. The identical value suggests a Windows driver (WDDM) ceiling rather than the real need, so spilling into shared system memory cannot be ruled out; it would cost speed, not crash.
- No run ran out of memory, and the accurate feature time stayed at 92–93 s.
- **If more headroom is ever needed:** unload fast mode while an accurate job runs, or don't keep so400m resident between jobs. The second option costs ~2 min per accurate job.


## 7.5b Alerts: content, snapshot, cooldown

**Message** (`services/notification_service.py`, `alert_text`): label, confidence, mode, peak time in the video, filename, timestamp. For example:

```
VioDetect alert: Robbery (66%)
Detected: Robbery | Confidence: 66.4% | Mode: accurate (SigLIP2-so400m)
Peak in video: 0:42–0:44 | File: Robbery102_x264.mp4 | Time: 2026-12-06 19:30:00
```

**Snapshot**
- The engine takes the middle frame of the **peak segment** while the upload still exists.
- It is stored as `backend/snapshots/<job_id>.jpg` (git-ignored: frames may show people) and served at `GET /api/v3/jobs/<id>/snapshot`.
- The API never returns local file paths.
- Email gets it as an attachment (`peak_snapshot.jpg`); Telegram sends it with `sendPhoto`, falling back to `sendMessage` when there is no snapshot.

**Cooldown:** 60 s per source (`VIODETECT_ALERT_COOLDOWN_S`; the source is the upload's filename). A second alert from the same source within the cooldown is logged and not sent.

**Secrets:** only from environment variables (`SMTP_USERNAME`, `SMTP_PASSWORD`, `SMTP_SERVER`, `SMTP_PORT`, `TELEGRAM_BOT_TOKEN`).
- None were set on this machine on 2026-12-06. Since then, `TELEGRAM_BOT_TOKEN` (2026-12-06) and `SMTP_USERNAME` / `SMTP_PASSWORD` (2026-12-18, a Gmail app password) are set as user environment variables. The backend reads them only when it is started from a new process. Without them, email or Telegram is skipped with a log line.
- The bot token is part of the Telegram URL, so failed requests log only the exception type.

**Tests** (`test_phase7_alerts.py`, fake SMTP and Telegram senders, nothing sent):
- the message fields;
- the JPEG attached to email and in the Telegram `sendPhoto` body, with the text fallback;
- the cooldown per source;
- fast mode bypasses the settings threshold, accurate respects it;
- missing credentials are skipped quietly;
- the full path job → snapshot → alert, with no local path in the API;
- the snapshot from a real video lies inside the peak segment.

**Real alert tests** (on a copy of the database, never the live one; the live database hash was unchanged afterwards):
- **Telegram, 2026-12-06:** one real test alert (fast mode, Robbery102) was sent OK.
- **E-mail, 2026-12-18, full alert path:**
  - Setup: the backend ran on the 9.5 database copy (`D:\kiran\.tmp\p95\`) with `VIODETECT_ALERTS=1` and the SMTP credentials from the user environment. Telegram was switched off in the copy's settings for the test (restored afterwards) and its token was blanked in the process, so only e-mail could be sent.
  - One fast-mode upload of Fighting042_x264 (UCF-Crime test set) went through job → snapshot → alert. The snapshot was the peak frame at 26.8 s (18.5 KB).
  - The e-mail was **received with `peak_snapshot.jpg` attached** (confirmed by the user).

## 7.6 End-to-end check through the current frontend

**Setup** (2026-12-06 20:00–20:50)
- Backend `app.py` on :5000, against a **copy** of `database.db` with `VIODETECT_ALERTS=0`. The live settings have email on.
- The unchanged frontend, built with `vite build` into a temp folder and served with `vite preview` on :8090. The Vite dev server accepted connections but never answered requests, and port 8080 was taken by an unrelated process.
- Requests were sent exactly as `src/api/predictionApi.ts` sends them (same routes, form fields and JSON), with the browser `Origin`.
- Pages were rendered in headless Chrome (separate profile) and inspected as screenshots.
- **Not covered:** clicking through the upload dialog and the webcam button in a real browser. No browser-automation tool was available.

| check | result |
|---|---|
| Upload (`POST /predict`, Shooting008, fast) | 200, `Access-Control-Allow-Origin` = frontend origin. Violent / Suspicious activity / 0.79; peak 1.7–3.4 s; snapshot taken. **13.5 s** server time (16.1 s at the client). |
| Accurate (`POST /api/v3/analyze`, Assault006) | 202 → stages decode → features → head → done. **Group tier "Theft"** (likely Robbery, Shoplifting): wrong, the true class Assault is in Violence. p_anomalous 1.00 (Violent). Peak 118–127 s; snapshot 200 image/jpeg (18.6 KB). Server time 183.5 s on first use (model load + warm-up 104 s; features 77 s). |
| History page + `GET /history` | renders; the 2 new rows on top; every row has the `HistoryItem` keys, plus the v3 columns |
| Analytics page + `GET /analytics` | stat cards correct (41 total, 2 today); all `AnalyticsData` keys + `byMode`/`byDecisionTier` |
| Analytics charts | **axes drawn, no bars or pie** in headless Chrome, even with a 60 s render budget. The scales match the data, so this is most likely Recharts' animation under headless virtual time. **To confirm in a real browser.** |
| Settings page + `GET/POST /settings` | renders; CORS preflight OK; POST round-trip (threshold 0.60 → 0.65 on the copy) shown on the page |
| Webcam `POST /predict-frame` | 503 `"Live mode is being upgraded"` with CORS headers. `useWebcam.ts` catches non-OK responses and logs them; the dashboard keeps working. **No message is shown in the UI** (Phase 8). |
| Upload rules | `.txt` → 415 with the allowed list |
| Live `database.db` afterwards | unchanged: 39 rows, 0 jobs, threshold 0.60 |

**A crash found and fixed during this check**
- The first end-to-end run **crashed the backend** (exit code 139, no Python traceback) while accurate mode loaded on first use.
- Measured cause: `SiglipVisionModel.from_pretrained` on the full so400m checkpoint used **+8.5 GB of commit memory** (fp32, text tower included). The 8 GB laptop had 0.5–0.9 GB of RAM free at the time (Chrome, VS Code, the Vite build).
- Fix: `inference/vision_weights.py` derives, once, a **vision-only fp16 copy** of each pinned checkpoint, read tensor by tensor. The files are `D:\kiran\.cache\viodetect\vision_fp16\…`: 857 MB for so400m, 186 MB for SigLIP2-B.
- The copy is **bit-identical** to `from_pretrained(torch_dtype=float16)`: 448/448 and 208/208 tensors (tested).

| load (CPU part) | full checkpoint | vision fp16 copy |
|---|---|---|
| so400m | 28 s, +8.49 GB commit | **2 s, +1.60 GB** |
| SigLIP2-B | 8 s, +1.67 GB | **3 s, +0.35 GB** |

With the fix, the second end-to-end run completed. The lowest available commit was 6.1 GB, against 3.3 GB on a bare load before the fix.

**GPU memory during the end-to-end run** (MX450, 2,048 MiB)
- nvidia-smi peaked at 1,916 MiB, the same plateau as in 7.5. PyTorch's peak allocation was 1,240 MB.
- No errors, and no slowdown: accurate features took 77 s, against 92–93 s in 7.2/7.5.
- So "unload fast mode during accurate jobs" was **not needed**, and it was not implemented.

**Shown by the screenshots** (current frontend; Phase 8 work)
- The texts still describe the old model: "Model V2 Active", "ResNet50 V2", "Extracts 30 frames with Top-3 probability aggregation", "single-frame inference".
- The upload card says "Up to 100MB"; the backend now allows 500 MB.
- History shows SQLite's **UTC** timestamps (e.g. 15:11 for 20:41 local); this predates v3.
- For accurate group answers, history shows the top-1 class (Robbery) while the answer was the group (Theft). The tier is stored but not displayed yet.

## Phase 7 summary

| step | commit | what |
|---|---|---|
| 7.1 | 8944a3a | model bundles; reproduce the trained ensembles exactly |
| 7.2 | dbab8f0 | video → features on the laptop = Kaggle features; MX450 times |
| 7.3 | 19d90f3 | violent/non-violent thresholds (validation, recall 0.95) |
| 7.4 | a788061 | job queue + additive DB migration with backup |
| 7.5 | de5d18e | routes, engine, `/predict` on fast mode, TensorFlow out |
| 7.5b | c975798 | alerts with peak time + snapshot, cooldown |
| 7.6 | (this) | end-to-end check, low-memory weight loading, README |
