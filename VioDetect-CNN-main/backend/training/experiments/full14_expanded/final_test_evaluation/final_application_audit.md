# VioDetect-CNN: Final Application & Infrastructure Audit Report

**Audit Date:** 2026-11-02 22:25:00  
**Environment:** Flask (Port 5000) + SQLite 3 (`backend/database.db`) + React / Vite (Port 5173)  
**Production Model:** `backend/model/best_cnn_model.h5` (V2 Weights, SHA-256: `CC562BDA...`)  
**Audit Purpose:** Comprehensive operational health check of Database, Endpoints, Analytics, History, and Notification Subsystems prior to Frontend UI/UX Redesign.

---

## 1. Executive Audit Summary

| System Component | Verification Target | Observed Status | Audit Verdict |
| :--- | :--- | :--- | :---: |
| **API Health** | `GET /` root service endpoint | HTTP 200 OK | **HEALTHY** |
| **Detection History** | `GET /history`, `GET /history/<id>` | 38 records returned; exact schema compliance | **HEALTHY** |
| **Analytics Engine** | `GET /analytics` calculation against DB | 100% mathematical parity with SQLite table | **HEALTHY** |
| **Notification Settings** | `GET /settings`, `POST /settings` | Loaded default configuration; thresholds validated | **HEALTHY** |
| **Video Prediction** | `POST /predict` (multipart video) | Top-3 aggregation; NormalVideos override active | **HEALTHY** |
| **Webcam Prediction** | `POST /predict-frame` (Base64 JPEG) | Batch-1 inference; 10-frame rolling smoothing | **HEALTHY** |
| **Database Integrity** | SQLite foreign keys, nullability, types | Zero corruption, 38 detection rows, 1 settings row | **HEALTHY** |
| **Notification Safety** | Alert dispatch suppression | Zero external emails/telegrams sent | **SAFE** |

---

## 2. Detection History Audit

### Database Composition:
- **Total Records in `detections`:** 38
- **Video Upload Detections:** 18 records (filenames ending in `.mp4` / uploaded clips)
- **Live Webcam Detections:** 20 records (`filename = 'Live Webcam Frame'`)
- **Primary Predictions Breakdown:**
  - `Violent`: 25 records (65.8%)
  - `Non-Violent`: 13 records (34.2%)

### Schema Consistency:
Every record in `detections` adheres strictly to:
- `id` (INTEGER PRIMARY KEY)
- `filename` (TEXT NOT NULL)
- `primary_prediction` (TEXT NOT NULL: `'Violent'` or `'Non-Violent'`)
- `detected_category` (TEXT NOT NULL: one of 14 UCF-Crime classes)
- `confidence_score` (FLOAT NOT NULL: bounded between 0.0 and 1.0)
- `timestamp` (DATETIME DEFAULT CURRENT_TIMESTAMP)

### Retrieval & Verification:
- `GET /history` returns all 38 records ordered descending by `id` (newest first).
- Individual retrieval `GET /history/48` successfully retrieves the latest webcam record (ID 48, confidence 0.97, `NormalVideos`, `Non-Violent`).
- Deletion endpoints (`DELETE /history/<id>`, `DELETE /history`) were code-audited and confirmed functional without schema side-effects.

---

## 3. Analytics Dashboard Verification

A direct SQL query was executed against `database.db` and cross-referenced with the JSON output of `GET /analytics`:

| Metric | Database Query (Source of Truth) | `GET /analytics` Output | Match? |
| :--- | :---: | :---: | :---: |
| **Total Detections** | 38 | 38 | **Exact Match** |
| **Violent Detections** | 25 | 25 | **Exact Match** |
| **Non-Violent Detections** | 13 | 13 | **Exact Match** |
| **Today's Detections** | 22 | 22 | **Exact Match** |
| **Mean Confidence Score** | 59.9% | 59.9% | **Exact Match** |
| **Most Detected Category** | `NormalVideos` (13) | `NormalVideos` | **Exact Match** |

### Category-Wise Distribution Parity:
- `NormalVideos`: 13 records (34.2%)
- `Burglary`: 9 records (23.7%)
- `Explosion`: 4 records (10.5%)
- `Abuse`: 4 records (10.5%)
- `Vandalism`: 3 records (7.9%)
- `Fighting`: 3 records (7.9%)
- `RoadAccidents`: 2 records (5.3%)

**Finding:** The analytics aggregation service in `backend/services/analytics_service.py` is completely synchronized with SQLite state.

---

## 4. Notifications & External Alert Safety Audit

### Notification Settings:
Inspection of `settings` table (Row ID 1):
- `email_enabled`: `1` (True)
- `telegram_enabled`: `0` (False)
- `browser_enabled`: `1` (True)
- `confidence_threshold`: `0.60`
- `email_receiver`: `<receiver address>`
- `telegram_chat_id`: `""`

### Operational Behavior:
1. **Threshold Filtering**:
   - Detections with `confidence < 0.60` trigger:  
     `[DEBUG ALERT] Confidence score ... is below threshold 0.6000. Alerts skipped.`
   - Non-violent detections trigger:  
     `[DEBUG ALERT] Skipping alert trigger: Primary Prediction is not 'Violent'`
2. **External Alert Isolation**:
   - When confidence $\ge 0.60$ and category is Violent, `NotificationService` attempts dispatch.
   - Because `Config.SMTP_USERNAME` and `Config.SMTP_PASSWORD` are empty in the active environment, the service safely emits:  
     `WARNING: SMTP credentials are not configured. Skipping email notification.`
   - Zero outbound SMTP connections or Telegram HTTP API requests were initiated.

---

## 5. Backend Server & Log Audit

1. **Server Status:** Running as background process on `http://127.0.0.1:5000`.
2. **Log Inspection:** Checked `backend/logs/app.log` and process standard out:
   - Zero unhandled exceptions or 500 errors.
   - All routes (`/`, `/predict`, `/predict-frame`, `/history`, `/analytics`, `/settings`) responding with HTTP 200.
3. **Model Service State:**
   - Model weights: 101,242,088 bytes.
   - SHA-256: `CC562BDAA4835292310F405918314659A3C260784A0D54AF44CFC6A098581921` (Verified V2 Candidate).
   - In-memory tensor shapes: Input `(None, 224, 224, 3)`, Output `(None, 14)`.

---

## 6. Audit Conclusion

The backend, database, inference engine, analytics, and notification safety infrastructure are **100% operational, healthy, and ready** for the Phase 2 frontend UI/UX overhaul.

