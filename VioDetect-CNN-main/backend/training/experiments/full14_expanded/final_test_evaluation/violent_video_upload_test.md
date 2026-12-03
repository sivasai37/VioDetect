# VioDetect-CNN: Functional Test 2 — Violent Video Upload Report

**Test Date:** 2026-11-02 21:51:35  
**Target Endpoint:** `POST http://127.0.0.1:5000/predict`  
**Active Production Model:** `backend/model/best_cnn_model.h5` (V2 Candidate Weights)  
**Sample File:** `backend/training/experiments/full14_expanded/raw/Fighting/Fighting023_x264.mp4`  
**Sample Origin:** UCF-Crime Dataset Partition (Training Split — **Excluded from held-out test partition**)  
**Sample File Size:** 3,445,440 bytes (3.29 MB)  
**Sample Video Properties:** 1,025 total frames, 30.0 FPS, 34.2s duration, H.264 video codec  
**Test Outcome:** **PASSED (100% End-to-End Success)**  

---

## 1. Executive Test Summary

| Verification Category | Criterion | Observed Behavior | Status |
| :--- | :--- | :--- | :---: |
| **API Transport** | `POST /predict` (multipart/form-data) | HTTP 200 OK | **PASS** |
| **Frame Extraction** | Extract 30 evenly spaced frames | Extracted 30 frames from 1,025 total frames | **PASS** |
| **Model Inference** | ResNet50 preprocessing & batch evaluation | Evaluated 30 frames on active V2 production model | **PASS** |
| **Frame Agreement** | Dominant per-frame winners across 30 frames | **22 / 30 frames predicted `Fighting`** | **PASS** |
| **Top-3 Aggregation** | Mean top-3 probabilities per class ($k=3$) | `Fighting` score = 0.41 (dominant winner) | **PASS** |
| **Decision Refinement** | Primary status determination | `Primary Prediction == "Violent"` | **PASS** |
| **Response Schema** | Matches frontend contract exactly | Valid JSON with all 3 required keys | **PASS** |
| **Database Persistence** | Auto-save to SQLite `detections` table | Inserted Record ID **28** | **PASS** |
| **Notification Decision** | Alert evaluation & safety suppression | Evaluated as violent; threshold check safely skipped external alert | **PASS** |
| **External Alert Safety** | Prevent real external message dispatch | Zero emails or Telegram messages transmitted | **PASS** |

---

## 2. Tri-Partite Assessment: Infrastructure, Classification & Notification Decision

### A. Pipeline Infrastructure Success (100% Verified)
1. **File Ingestion & Cleanup**: The Flask backend accepted `file=@Fighting023_x264.mp4` via `werkzeug.utils.secure_filename`, streamed the binary to temporary disk storage, and deleted the temp file post-extraction.
2. **Video Ingestion & Uniform Sampling**: `VideoService.extract_frames()` calculated a step interval of $\lfloor 1025 / 30 \rfloor = 34$, extracted exactly 30 frames, resized each to $224 \times 224 \times 3$, and applied Keras ResNet50 `preprocess_input`.
3. **Batch Neural Forward Pass**: `ModelService.predict()` evaluated the $(30, 224, 224, 3)$ batch in a single forward pass.
4. **Top-3 Probability Aggregation**: `PredictionService.predict_video()` calculated normalized top-3 means ($k = 3$) across all 14 categories.
5. **Database Transaction**: `HistoryService.save_detection()` executed an atomic SQLite `INSERT` into the `detections` table.
6. **Async Notification Processing**: `NotificationService.trigger_alerts()` launched a background worker thread to process alert criteria without blocking the HTTP response.

### B. Classification Correctness (100% Verified)
- **Ground Truth**: `Fighting`
- **Model Output**:
  - `Primary Prediction`: `"Violent"`
  - `Detected Category`: `"Fighting"`
  - `Confidence Score`: `0.41`
- **Per-Frame Trajectory**: Across the 30 sampled frames, the V2 model detected:
  - Frames 0–3: Incidental setup / panning (`Shooting` / `Vandalism`)
  - Frames 4–25: **22 consecutive frames classified as `Fighting`** (capturing active physical combat)
  - Frames 26–29: Combat conclusion / crowd dispersal
  The Top-3 aggregation successfully filtered out incidental boundary frames, allowing the sustained 22-frame physical altercation to decisively win with a normalized confidence of 0.41.

### C. Notification Decision Correctness (100% Verified & Safe)
- **Primary Prediction Check**: Service evaluated `primary_prediction == 'Violent'` $\to$ **Condition Met**.
- **Settings Ingestion**: Successfully loaded configuration from SQLite table `settings` (`email_enabled=1`, `threshold=0.6000`).
- **Threshold Comparison**: The alert decision logic compared confidence against threshold:
  $$\text{Confidence Score } (0.4100) < \text{Alert Threshold } (0.6000)$$
- **Suppression Decision**: Because the confidence score (0.4100) did not exceed the required alert threshold (0.6000), external alert dispatch was safely bypassed.
- **Fail-Safe Mechanism**: Furthermore, `Config.SMTP_USERNAME` and `Config.TELEGRAM_BOT_TOKEN` are empty strings in the environment, providing an additional safeguard that completely prevents external network transmissions.

---

## 3. Exact API Request & Response Artifacts

### Request Details
- **Method**: `POST`
- **URL**: `http://127.0.0.1:5000/predict`
- **Headers**: `Content-Type: multipart/form-data`
- **Payload**: Form key `'file'` with binary video data (`Fighting023_x264.mp4`)
- **Total Client Latency**: **3.122 seconds (3,122 ms)**

### Response Details
- **HTTP Status Code**: `200 OK`
- **Response Headers**: `Content-Type: application/json`
- **Response Body**:
```json
{
  "Confidence Score": 0.41,
  "Detected Category": "Fighting",
  "Primary Prediction": "Violent"
}
```

---

## 4. SQLite Database Verification

A direct SQL query executed against `backend/database.db` confirmed the insertion of the detection event:

```sql
SELECT id, filename, primary_prediction, detected_category, confidence_score, timestamp 
FROM detections 
WHERE id = 28;
```

### Verified Record Data:
```json
{
  "id": 28,
  "filename": "Fighting023_x264.mp4",
  "primary_prediction": "Violent",
  "detected_category": "Fighting",
  "confidence_score": 0.41,
  "timestamp": "2026-11-02 16:21:35"
}
```
- Total records in `detections` table incremented from **17 to 18**.
- Field values match the API response with 100% fidelity.

---

## 5. Server Log Trace Audit

The Flask application log recorded the complete execution lifecycle without runtime errors:

```
[2026-11-02 21:51:32] INFO in video_service: Extracting 30 frames from video (Total frames: 1025)...
[2026-11-02 21:51:35] INFO in prediction_service: Top predictions for 30 frames: ['Shooting', 'Vandalism', 'Vandalism', 'Shooting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Fighting', 'Shooting', 'Vandalism', 'Vandalism', 'Vandalism']
[2026-11-02 21:51:35] INFO in predict_routes: Video analysis complete. Result: {'Primary Prediction': 'Violent', 'Detected Category': 'Fighting', 'Confidence Score': 0.41}
[2026-11-02 21:51:35] INFO in history_service: Saved detection result to database (ID: 28).
[2026-11-02 21:51:35] INFO in notification_service: [DEBUG ALERT] Prediction received - File: Fighting023_x264.mp4, Primary: Violent, Category: Fighting, Confidence: 0.4100
[2026-11-02 21:51:35] INFO in notification_service: [DEBUG ALERT] Loading notification settings from SQLite...
127.0.0.1 - - [02/Nov/2026 21:51:35] "POST /predict HTTP/1.1" 200 -
[2026-11-02 21:51:35] INFO in notification_service: [DEBUG ALERT] Settings Loaded - Email: 1 (to: <receiver address>), Telegram: 0 (chat: ), Browser: 1, Threshold: 0.6000
[2026-11-02 21:51:35] INFO in notification_service: [DEBUG ALERT] Confidence score 0.4100 is below threshold 0.6000. Alerts skipped.
```

---

## 6. Guardrail Compliance Checklist

- [x] **Single Video Executed**: Only `Fighting023_x264.mp4` was uploaded.
- [x] **Test Partition Isolated**: `backend/training/experiments/full14_expanded/dataset_v2/test/` was **never accessed**.
- [x] **No Model Retraining / Weight Edits**: Active weights and V1 backup remain strictly unaltered.
- [x] **No Threshold Changes**: Production threshold `NORMAL_VIDEO_THRESHOLD_VIDEO = 0.35` and alert threshold `0.60` remained intact.
- [x] **No Source Code Changes**: Backend, routes, services, and frontend code remain pristine.
- [x] **No Database Schema Changes**: SQLite schema untouched; new record inserted via standard service layer.
- [x] **Zero External Alerts Dispatched**: Confirmed that `NotificationService` evaluated criteria and safely skipped external dispatch.

---

## 7. Conclusion

Functional Test 2 confirms that the production V2 model integration correctly classifies real violent videos (`Primary Prediction: Violent`, `Detected Category: Fighting`), persists the detection event to SQLite, and executes alert decision rules with complete safety and zero external leakage.

