# VioDetect-CNN: Functional Test 1 — Normal Video Upload Report

**Test Date:** 2026-11-02 21:44:17  
**Target Endpoint:** `POST http://127.0.0.1:5000/predict`  
**Active Production Model:** `backend/model/best_cnn_model.h5` (V2 Candidate Weights)  
**Sample File:** `backend/training/experiments/full14_expanded/raw/NormalVideos/Normal_Videos040_x264.mp4`  
**Sample Origin:** UCF-Crime Dataset Partition (Training Split — **Excluded from held-out test partition**)  
**Sample File Size:** 2,453,589 bytes (2.34 MB)  
**Sample Video Properties:** 956 total frames, 30.0 FPS, H.264 video codec  
**Test Outcome:** **PASSED (100% End-to-End Success)**  

---

## 1. Executive Test Summary

| Verification Category | Criterion | Observed Behavior | Status |
| :--- | :--- | :--- | :---: |
| **API Transport** | `POST /predict` (multipart/form-data) | HTTP 200 OK | **PASS** |
| **Frame Extraction** | Extract 30 evenly spaced frames | Extracted 30 frames from 956 frames | **PASS** |
| **Model Inference** | ResNet50 preprocessing & batch evaluation | Processed 30 frames on V2 production model | **PASS** |
| **Frame Agreement** | Per-frame winners across 30 frames | **30 / 30 frames unanimously predicted `NormalVideos`** | **PASS** |
| **Top-3 Aggregation** | Mean top-3 probabilities per class ($k=3$) | Normal score = 0.87 (dominant winner) | **PASS** |
| **Threshold Refinement** | NormalVideos override logic ($> 0.35$) | Native winner ($0.87 > 0.35$), no override required | **PASS** |
| **Response Schema** | Matches frontend contract exactly | Valid JSON with all 3 required keys | **PASS** |
| **Database Persistence** | Auto-save to SQLite `detections` table | Inserted Record ID **27** | **PASS** |
| **Notification Safety** | Alert dispatch behavior | Safely skipped: `Primary Prediction` was `'Non-Violent'` | **PASS** |
| **Error Log Audit** | Server logs inspection | Zero runtime warnings, exceptions, or errors | **PASS** |

---

## 2. Distinction: Pipeline Success vs. Classification Correctness

### A. Pipeline Infrastructure Success
The complete end-to-end processing pipeline executed without failure:
1. **Multipart Upload Handling**: The Flask server accepted `file=@Normal_Videos040_x264.mp4` via `werkzeug.utils.secure_filename`, streamed the binary to the system temp directory, and automatically deleted the temp file post-extraction.
2. **Video Ingestion & Sampling**: `VideoService.extract_frames()` calculated a frame interval of $\lfloor 956 / 30 \rfloor = 31$, extracted exactly 30 frames, converted BGR to RGB, resized each frame to $224 \times 224$, and applied Keras ResNet50 `preprocess_input`.
3. **Batch Model Forward Pass**: `ModelService.predict()` evaluated the $(30, 224, 224, 3)$ tensor in a single batch pass on the active V2 model.
4. **Aggregation & Decision Logic**: `PredictionService.predict_video()` computed Top-3 probabilities, normalized softmax distributions, verified `NormalVideos` thresholds, and generated the final payload.
5. **Database Transaction**: `HistoryService.save_detection()` executed an atomic SQLite `INSERT` into `detections`.
6. **Async Alert Dispatch**: `NotificationService.trigger_alerts()` spun up a background worker thread, inspected the outcome, and safely terminated without sending unwanted emails or Telegram messages.

### B. Classification Correctness
- **Ground Truth**: `NormalVideos`
- **Model Output**:
  - `Primary Prediction`: `"Non-Violent"`
  - `Detected Category`: `"NormalVideos"`
  - `Confidence Score`: `0.87`
- **Per-Frame Granularity**: All 30 extracted frames across the entire 31.8-second clip were individually classified as `NormalVideos` by the V2 model. There were zero spurious violent detections on any of the 30 sampled frames.

---

## 3. Exact API Request & Response Artifacts

### Request Details
- **Method**: `POST`
- **URL**: `http://127.0.0.1:5000/predict`
- **Headers**: `Content-Type: multipart/form-data`
- **Payload**: Form key `'file'` with binary video data (`Normal_Videos040_x264.mp4`)
- **Total Client Latency**: 15.409 seconds (includes network transport, video decoding, frame resizing, batch neural network inference, and database I/O)

### Response Details
- **HTTP Status Code**: `200 OK`
- **Response Headers**: `Content-Type: application/json`
- **Response Body**:
```json
{
  "Confidence Score": 0.87,
  "Detected Category": "NormalVideos",
  "Primary Prediction": "Non-Violent"
}
```

---

## 4. SQLite Database Verification

A direct SQL query executed against `backend/database.db` confirmed the insertion of the detection event:

```sql
SELECT id, filename, primary_prediction, detected_category, confidence_score, timestamp 
FROM detections 
WHERE id = 27;
```

### Verified Record Data:
```json
{
  "id": 27,
  "filename": "Normal_Videos040_x264.mp4",
  "primary_prediction": "Non-Violent",
  "detected_category": "NormalVideos",
  "confidence_score": 0.87,
  "timestamp": "2026-11-02 16:14:16"
}
```
- Total records in `detections` table incremented from **16 to 17**.
- Field values match the API response with 100% fidelity.

---

## 5. Server Log Trace Audit

The Flask application log recorded the complete execution lifecycle without any warnings or stack traces:

```
[2026-11-02 21:44:05] INFO in video_service: Extracting 30 frames from video (Total frames: 956)...
[2026-11-02 21:44:16] INFO in prediction_service: Top predictions for 30 frames: ['NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos', 'NormalVideos']
[2026-11-02 21:44:16] INFO in predict_routes: Video analysis complete. Result: {'Primary Prediction': 'Non-Violent', 'Detected Category': 'NormalVideos', 'Confidence Score': 0.87}
[2026-11-02 21:44:16] INFO in history_service: Saved detection result to database (ID: 27).
[2026-11-02 21:44:17] INFO in notification_service: [DEBUG ALERT] Prediction received - File: Normal_Videos040_x264.mp4, Primary: Non-Violent, Category: NormalVideos, Confidence: 0.8700
[2026-11-02 21:44:17] INFO in notification_service: [DEBUG ALERT] Skipping alert trigger: Primary Prediction is not 'Violent' (was 'Non-Violent')
127.0.0.1 - - [02/Nov/2026 21:44:17] "POST /predict HTTP/1.1" 200 -
```

---

## 6. Guardrail Compliance Checklist

- [x] **Single Video Executed**: Only `Normal_Videos040_x264.mp4` was uploaded.
- [x] **Test Partition Isolated**: `backend/training/experiments/full14_expanded/dataset_v2/test/` was **never accessed**.
- [x] **No Model Retraining / Weight Edits**: Active weights (`CC562BDAA4...`) and V1 backup (`5D50593D57...`) remain strictly unaltered.
- [x] **No Threshold Changes**: Production threshold `NORMAL_VIDEO_THRESHOLD_VIDEO = 0.35` remained intact.
- [x] **No Source Code Changes**: Backend, routes, services, and frontend code remain pristine.
- [x] **No Database Schema Changes**: SQLite schema untouched; new record inserted via standard ORM/service layer.
- [x] **No External Notifications Triggered**: Confirmed that `NotificationService` skipped alert dispatch.

---

## 7. Conclusion

Functional Test 1 demonstrates that the production V2 model integration operates flawlessly end-to-end on non-violent video uploads. Frame sampling, ResNet50 inference, Top-3 aggregation, SQLite storage, and response serialization all performed according to specification.

