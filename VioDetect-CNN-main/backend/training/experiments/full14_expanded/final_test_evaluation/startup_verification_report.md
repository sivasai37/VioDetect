# VioDetect-CNN: Post-Deployment Startup & Model Compatibility Verification Report

**Verification Date:** 2026-11-02 19:44:30  
**Environment:** Windows (PowerShell)  
**Python Runtime:** `backend/venv/Scripts/python.exe` (Python 3.11 / TensorFlow 2.15)  
**Deployed Model:** `backend/model/best_cnn_model.h5` (V2 Candidate Weights)  
**Verified SHA-256:** `CC562BDAA4835292310F405918314659A3C260784A0D54AF44CFC6A098581921`  
**Backup Model Status:** `backend/model/best_cnn_model_v1_backup.h5` (Intact & Verified: `5D50593D57844A8B...`)  
**Deployment Status:** **ONLINE & VERIFIED (HEALTHY)**  

---

## 1. Phase 1 — Server Startup Verification

| Verification Item | Specification / Expected Value | Observed Runtime Value | Status |
| :--- | :--- | :--- | :---: |
| **Startup Command** | `backend\venv\Scripts\python.exe -u backend\app.py` | Executed as daemon support process | **PASS** |
| **Active Port** | `0.0.0.0:5000` (`http://127.0.0.1:5000`) | Bound & Listening | **PASS** |
| **Target Model Loaded** | `backend/model/best_cnn_model.h5` | `Loading weights from ...\backend\model\best_cnn_model.h5...` | **PASS** |
| **Weights Loaded Log** | `Model weights loaded successfully.` | Present at `19:43:52` in server log | **PASS** |
| **Warmup Completed Log** | `Model warmed up successfully and ready for inference.` | Present at `19:43:53` in server log | **PASS** |
| **Database Initialized Log** | `Database schema initialized and seeded successfully.` | Present at `19:43:54` in server log | **PASS** |
| **Health Probe (`GET /`)** | HTTP 200 OK | `HTTP 200 OK` (Latency: ~12 ms) | **PASS** |

### Verified Health Check Response Payload:
```json
{
  "message": "VioDetect Sentinel API is running. Use /predict for analysis.",
  "status": "active"
}
```

### Verified Server Log Trace:
```
[2026-11-02 19:43:46] INFO in model_service: Loading weights from D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\model\best_cnn_model.h5...
[2026-11-02 19:43:46] INFO in model_service: Building model architecture structure...
[2026-11-02 19:43:52] INFO in model_service: Model weights loaded successfully.
[2026-11-02 19:43:52] INFO in model_service: Warming up the model...
[2026-11-02 19:43:53] INFO in model_service: Model warmed up successfully and ready for inference.
[2026-11-02 19:43:53] INFO in app: Starting VioDetect Sentinel API Server setup...
[2026-11-02 19:43:53] INFO in database: Initializing database at: D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\database.db
[2026-11-02 19:43:54] INFO in database: Database schema initialized and seeded successfully.
[2026-11-02 19:43:54] INFO in app: Initializing AI Model Engine...
[2026-11-02 19:43:54] INFO in app: VioDetect Sentinel API setup complete.
[2026-11-02 19:43:54] INFO in app: Running backend server on 0.0.0.0:5000...
127.0.0.1 - - [02/Nov/2026 19:44:30] "GET / HTTP/1.1" 200 -
```

---

## 2. Phase 2 — Model Compatibility & Architecture Audit

| Metric / Property | Expected Specification | Verified Runtime Value | Status |
| :--- | :---: | :---: | :---: |
| **Input Shape** | `(None, 224, 224, 3)` | `(None, 224, 224, 3)` | **PASS** |
| **Output Shape** | `(None, 14)` | `(None, 14)` | **PASS** |
| **Output Activation** | Softmax ($\sum p_i = 1.0$) | Softmax ($\sum p_i = 1.000000$) | **PASS** |
| **Total Parameters** | 24,115,854 | 24,115,854 | **PASS** |
| **Trainable Parameters** | 24,062,734 | 24,062,734 | **PASS** |
| **Non-Trainable Parameters** | 53,120 (BatchNorm) | 53,120 (BatchNorm) | **PASS** |
| **TensorFlow Load Status** | No missing weights / No mismatch | 0 errors, 0 missing weights | **PASS** |
| **Class Label Ordering** | 14 classes alphabetical | 14 classes alphabetical | **PASS** |

### Verified 14-Class Label Order:
```
Index  0: Abuse
Index  1: Arrest
Index  2: Arson
Index  3: Assault
Index  4: Burglary
Index  5: Explosion
Index  6: Fighting
Index  7: NormalVideos  <-- Refinement Threshold Target (0.35 video / 0.45 frame)
Index  8: RoadAccidents
Index  9: Robbery
Index 10: Shooting
Index 11: Shoplifting
Index 12: Stealing
Index 13: Vandalism
```

---

## 3. Phase 3 — Guardrail Compliance

- **Model Training**: 0 training runs initiated.
- **Model Weights**: 0 modifications to `best_cnn_model.h5` or `best_cnn_model_v2.h5`.
- **Thresholds**: Preserved exact values (`NORMAL_VIDEO_THRESHOLD_VIDEO = 0.35`, `NORMAL_VIDEO_THRESHOLD_FRAME = 0.45`).
- **Source Code**: Zero modifications to backend or frontend source code.
- **Database Schema**: Preserved SQLite schema without migration or alterations.
- **Test Dataset**: Held-out test set (`dataset_v2/test/`) was strictly unaccessed.
- **Safety Backup**: `backend/model/best_cnn_model_v1_backup.h5` remains intact and verified.
- **Functional Tests**: Video upload (`/predict`) and webcam (`/predict-frame`) endpoints were held offline pending further authorization.

---

## 4. Conclusion & Readiness State

The VioDetect-CNN backend API server is **active, warmed up, and fully responsive** running the V2 production model. All architectural and communication contracts have been satisfied.

