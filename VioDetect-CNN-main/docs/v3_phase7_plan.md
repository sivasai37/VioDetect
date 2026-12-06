# VioDetect v3 — Phase 7 plan: Flask backend for the v3 models

Status: 2026-12-06. Plan approved 2026-12-06. The items marked ❓ below were open questions; the decisions are:

1. **so400m:** download `google/siglip2-so400m-patch14-384` at the pinned Kaggle revision into `D:\kiran\.cache`. Load only the vision tower, in fp16. Measure the real MX450 time (7.2).
2. **Schema (§4):** approved. `database.db` is backed up first.
3. **Webcam:** option (a), a rolling buffer, built after 7.6.
4. **`/predict`:** runs fast mode. TensorFlow is taken out of the request path; the old model files are kept.
5. **Upload limit:** 500 MB.
6. **Fast-mode alerts:** on `binary.p_anomalous` ≥ threshold, labelled **"Suspicious activity"**, with no class claim.
7. **Step 4 datasets:** not pursued (`v3_step4_datasets.md`).

Models (your decision of 2026-12-06):
- **fast** = `app_fast_t2_siglip` (SigLIP2-B, text-init MIL). It returns top-3 only, with no confident class claim (Phase 5 e).
- **accurate** = `app_q2_mil_so400m` at **8 segments**, calibration target **0.80**. It returns a three-tier answer: class / group / "uncertain" + top-3 (Phase 5 e).

## 1. What the current backend does (read 2026-12-06)

- `app.py` loads a **TensorFlow** ResNet50 CNN (`model/best_cnn_model.h5`) at start-up. `/predict` samples 30 frames and returns `{"Primary Prediction", "Detected Category", "Confidence Score"}` **synchronously**.
- `/predict-frame` classifies single webcam frames with majority-vote smoothing.
- Every result is written to SQLite `detections` (id, filename, primary_prediction, detected_category, confidence_score, timestamp). `history`, `analytics` and `notification_service` read only these columns.
- The frontend (`src/api/predictionApi.ts`) calls `/predict`, `/predict-frame`, `/history` and `/analytics`.
- The v3 models need **PyTorch** (`venv-v3`: torch 2.5.1+cu121, transformers 4.53.3, decord, flask 3.0.2 already installed). TensorFlow isn't in venv-v3, so the old CNN and the v3 models can't share one process.

## 2. Architecture

```
upload ──► POST /api/v3/analyze ──► job row (queued) ──► 202 {job_id}
                                        │
                     single worker thread (one GPU job at a time)
                                        │
   decode (decord, same sampling as training) ─► backbone (SigLIP2-B | so400m) ─► head ensemble
        ─► temperature + decide() ─► result JSON ─► detections row + alerts ─► job row (done)
                                        │
frontend polls GET /api/v3/jobs/<id>  ◄─┘   (status, stage, progress %, result)
```

- **Asynchronous jobs.** Accurate mode is estimated at ~1.7 min per video on the MX450 (8 segments, not measured), which is too long for one HTTP request. A single worker thread processes jobs one at a time, so there is never more than one GPU job, which matches the laptop rule. Uploads wait in a FIFO queue.
- **Identical preprocessing to training.** Inference imports `training/v3/extract/clip_sampling.py`, `video_io.py` and `backbones.py` directly; it doesn't reimplement them. Model ids and revisions are pinned to the ones in the feature contract.
- **Model bundles** (`backend/model/v3/<mode>/`) are built by a script from the run folders:
  - member `best.pt` files, `ensemble.json`, `calibration*.json`, `config.yaml`;
  - a `manifest.json` with backbone id and revision, segment count, temperature, thresholds, source run and git commit.
  Weights are **not committed** (code + docs only); the bundle script rebuilds them.
- **Model loading.** SigLIP2-B stays resident (~0.2 GB fp16). so400m is loaded the first time accurate mode is used (~0.8 GB vision tower in fp16, per the Phase 4.3 estimate). An LRU of one backbone handles the case where both don't fit in the MX450's 2 GB.
- **Caches and temp files** live on D: (`training/v3/common/env.py`: `D:\kiran\.cache`, `D:\kiran\.tmp`). Each upload is stored under `D:\kiran\.tmp\uploads\<job_id>` and removed after processing, as the current `/predict` already does.

### Segments

| mode | segments | why | MX450 time / video |
|---|---|---|---|
| fast (t2) | **16** | Phase 4.2: 16 ≈ 32 on every metric | ~10 s (scaled from the measured 19 s / 32 segments) |
| accurate (q2) | **8** | your choice. Calibration was fitted at 8 segments (`calibration_8seg.json`) | ~1.7 min, **estimate**, to be measured in 7.2 |

## 3. API

| method | path | purpose |
|---|---|---|
| POST | `/api/v3/analyze` | multipart `file` and `mode` = `fast` \| `accurate` → `202 {job_id, position_in_queue}`. Checks extension and size (limit ❓, default 500 MB). |
| GET | `/api/v3/jobs/<job_id>` | `{status: queued\|running\|done\|failed, stage: decode\|features\|head, progress, result?, error?}` |
| GET | `/api/v3/models` | each mode: model, backbone and revision, segments, operating point, expected time, whether it's loaded |
| POST | `/predict` (existing) | ❓ kept for the current frontend: runs **fast** mode synchronously (~10 s) and returns the old three keys plus a `v3` block |
| POST | `/predict-frame` (existing) | ❓ see §6 |
| GET | `/history`, `/analytics`, settings | unchanged; new columns are returned when present |

### Result JSON

```json
{
  "mode": "accurate",
  "model": {"name": "app_q2_mil_so400m", "backbone": "google/siglip2-so400m-patch14-384@<rev>", "segments": 8, "bundle": "<manifest hash>"},
  "decision": {"tier": "class | group | uncertain | top3_only", "label": "Robbery", "group": "Theft", "confidence": 0.86},
  "top3": [{"class": "Robbery", "p": 0.86}, {"class": "Burglary", "p": 0.07}, {"class": "Stealing", "p": 0.03}],
  "groups": {"Theft": 0.96, "Violence": 0.02, "...": 0.0},
  "binary": {"violent": true, "p_anomalous": 0.97},
  "timeline": [{"t_start": 0.0, "t_end": 2.1, "score": 0.12}, "..."],
  "peak": {"t_start": 41.3, "t_end": 43.4},
  "video": {"duration_s": 63.2, "fps": 30.0, "frames": 1896},
  "timing_s": {"decode": 3.1, "features": 98.4, "head": 0.02},
  "legacy": {"Primary Prediction": "Violent", "Detected Category": "Robbery", "Confidence Score": 0.86}
}
```

- **Fast mode** always returns `tier: "top3_only"`. No class is claimed as confident, because its calibration doesn't support that (Phase 5 e).
- **Accurate mode** uses `decide()` from `head/calibrate.py` with the stored thresholds (target 0.80).
- **timeline** is the MIL head's per-segment anomaly score (sigmoid of `seg_anomaly`) on the video's own time axis, taken from `segment_bounds`. It is a *relative* score, not a calibrated probability. That will be labelled in the API and the docs. Frame AUC on Anomaly_Test: t2 0.817, q2 0.879.
- **binary** (violent / non-violent): P(not Normal) against a threshold. ❗ No validation-fitted binary threshold exists yet. Step 7.3 fits one on the final protocol's validation predictions, the same way as the other thresholds; Anomaly_Test is not used.
- **legacy:**
  - `Detected Category` = the decided class, or the group name, or "Uncertain".
  - `Confidence Score` = the calibrated confidence of that answer.
  - `Primary Prediction` = from `binary`.

## 4. ❓ DB schema change (additive only, no data loss)

Before the migration, `database.db` is **copied** to `database.db.bak-<date>`; nothing is deleted. `init_db()` adds missing columns with `ALTER TABLE … ADD COLUMN`, which is idempotent and checked via `PRAGMA table_info`. Old rows keep NULL in the new columns, and every existing query still works.

**`detections`: new nullable columns**

| column | type | content |
|---|---|---|
| `mode` | TEXT | `fast` / `accurate` / `legacy_cnn` (old rows: NULL = legacy) |
| `model_version` | TEXT | bundle name + manifest hash |
| `decision_tier` | TEXT | class / group / uncertain / top3_only |
| `group_label` | TEXT | Theft / Violence / Fire / … |
| `top3_json` | TEXT | JSON list `[{class, p}]` |
| `timeline_json` | TEXT | JSON list of segment scores (≤ 32 floats + times) |
| `duration_s` | REAL | video length |
| `processing_s` | REAL | total wall time |

`detected_category` keeps the **top-1 class** for every row, even when the tier is group or uncertain. This keeps the analytics "by category" chart meaningful; the tier says how sure the model was.

**New table `analysis_jobs`** (so polling survives a server restart):

```sql
CREATE TABLE IF NOT EXISTS analysis_jobs (
  id TEXT PRIMARY KEY,                 -- uuid4
  filename TEXT NOT NULL,
  mode TEXT NOT NULL,                  -- fast | accurate
  status TEXT NOT NULL,                -- queued | running | done | failed
  stage TEXT, progress REAL DEFAULT 0,
  error TEXT,
  detection_id INTEGER REFERENCES detections(id),
  created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
  started_at DATETIME, finished_at DATETIME
);
```

On start-up, jobs left in `running` are marked `failed` ("server restarted"), and their upload is moved to `D:\kiran\.tmp\uploads\_crashed`.

**Settings: unchanged schema.** `confidence_threshold` keeps its meaning: an alert fires only when the **decided answer** (tier class or group, accurate mode) has calibrated confidence ≥ the threshold. "Uncertain" and fast-mode top-3-only results **never** alert by class. ❓ Should fast mode alert on `binary.p_anomalous` ≥ threshold?

## 5. Implementation steps (each step: tests → commit code + docs)

1. **7.1 Bundles + inference core.**
   - Write `backend/v3/inference/` (bundle loader, ensemble head, decide, timeline) and `scripts/make_v3_bundles.py`.
   - Test that, on cached features, the bundles reproduce the run folders' `predictions_16seg.csv` (t2) and `predictions_8seg.csv` (q2) **exactly** (same probabilities to 1e-5).
2. **7.2 Video → features parity, plus MX450 timing.**
   - Decode and encode ~20 UCF videos locally and compare with the Kaggle features: cosine ≥ 0.99 per segment (fp16, different GPU), the same top-1 and nearly identical probabilities.
   - Measure fast mode on the MX450 for those videos.
   - Accurate mode needs the so400m weights (❓ §6). Without them, 7.2 covers fast mode only.
3. **7.3 Binary threshold** (fit on validation, once per mode) and a small `calibrate.py` addition. Docs only report validation and Anomaly_Test.
4. **7.4 Job queue + DB migration.** Worker thread, `analysis_jobs`, migration with backup. Tests on a **copy** of `database.db` and with Flask's test client (fake model, CPU).
5. **7.5 Routes.**
   - `/api/v3/*`, `/predict` compatibility, history/analytics extended with the new columns, notifications rule.
   - A new `app.py` path runs in venv-v3 with no TensorFlow import (§6).
6. **7.6 End-to-end + docs.**
   - Upload real videos through the API (one at a time).
   - Write `docs/v3_phase7_backend.md`: API, result fields, what "uncertain" and the timeline mean, timings, limits.
   - The frontend changes are a separate step (Phase 8), which I'll ask about first.

## 6. ❓ Decisions needed before coding

1. **so400m weights for accurate mode.**
   - q2 can't run locally without `google/siglip2-so400m-patch14-384`: `model.safetensors` is **4.54 GB** (Hugging Face metadata, 2026-12-06), stored in `D:\kiran\.cache`, pinned to the Kaggle revision.
   - This conflicts with the earlier "no so400m model download" rule. It is under 20 GB, but I won't download it without your OK.
   - **If no:** accurate mode can only use the distilled SigLIP2-B student (`app_d*`, Phase 4.3, a smaller gain), or ship disabled.
2. **Webcam `/predict-frame`.** The v3 models classify **videos**, not single frames. Options:
   - (a) a rolling buffer: the frontend sends frames, the server keeps the last ~16 s and runs fast mode on 8 segments every ~5 s;
   - (b) keep the old CNN in a separate TF process;
   - (c) retire live mode for now.
   **I recommend (a).** It needs a new endpoint shape, so it would come after 7.6.
3. **Old CNN.** Remove TensorFlow from the request path (the files stay in `model/`, nothing deleted)? Is `/predict` → fast mode compatibility OK?
4. **Schema:** approve §4 (8 nullable columns + `analysis_jobs`)?
5. **Upload size limit**, default 500 MB?
