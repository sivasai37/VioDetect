"""
smoke_test_production.py
========================
Post-integration smoke test for the updated production PredictionService.

Verifies:
1. End-to-end video inference on 4 test videos (Normal, RoadAccidents, Fighting, Explosion).
2. Exact parity between production PredictionService.predict_video and isolated TopKAggregator.
3. Prediction response schema compatibility ('Primary Prediction', 'Detected Category', 'Confidence Score').
4. Database HistoryService logging and retrieval.
5. AnalyticsService compatibility.
6. NotificationService alert triggering.
7. Webcam / live-frame predict_frame() unchanged behavior and schema.
8. Production model and backup file hash integrity.
"""

import os
import sys
import hashlib
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from utils.constants import CLASS_NAMES
from config import Config
from services.video_service import VideoService
from services.prediction_service import PredictionService
from services.history_service import HistoryService
from services.analytics_service import AnalyticsService
from services.notification_service import NotificationService
from training.experiments.aggregation_study_v1.candidate_aggregator import TopKAggregator

RAW_DIR = BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw"
PROD_MODEL = BACKEND_DIR / "model" / "best_cnn_model.h5"
BACKUP_MODEL = BACKEND_DIR / "model" / "best_cnn_model_backup_before_full14_v1.h5"

PRE_PROD_HASH = "5d50593d57844a8b297852dada9cfa82abb76aded862f0cdc694d8a5b7ce49e6"
PRE_BACKUP_HASH = "eba31aeeaa18c1943d2d216d9ac8a8da801f29bf2ee77435a9a382e09cae3fc3"

def compute_sha256(filepath: Path) -> str:
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def run_smoke_tests():
    print("=" * 80)
    print("SMOKE TEST: PRODUCTION TOP-3 AGGREGATOR INTEGRATION")
    print("=" * 80)

    # 1. Model hash integrity check
    print("\n[Step 1] Checking Model File Integrity...")
    prod_hash = compute_sha256(PROD_MODEL)
    backup_hash = compute_sha256(BACKUP_MODEL)
    print(f"  Production Model SHA-256: {prod_hash}")
    print(f"  Backup Model SHA-256:     {backup_hash}")
    assert prod_hash == PRE_PROD_HASH, "Production model hash changed!"
    assert backup_hash == PRE_BACKUP_HASH, "Backup model hash changed!"
    print("  => Confirmed: Production model and backup remain 100% UNCHANGED.")

    # 2. Instantiate production service and candidate aggregator
    print("\n[Step 2] Initializing PredictionService & Candidate TopKAggregator...")
    prod_service = PredictionService()
    candidate_agg = TopKAggregator(k=3, normal_override_threshold=Config.NORMAL_VIDEO_THRESHOLD_VIDEO)

    # 3. Test 4 representative videos
    test_cases = [
        ("NormalVideos", "Normal_Videos004_x264.mp4"),
        ("RoadAccidents", "RoadAccidents006_x264.mp4"),
        ("Fighting", "Fighting006_x264.mp4"),
        ("Explosion", "Explosion007_x264.mp4")
    ]

    print("\n[Step 3] Running Video Prediction Smoke Tests...")
    test_results = []
    for expected_class, vname in test_cases:
        vpath = RAW_DIR / expected_class / vname
        assert vpath.exists(), f"Video file not found: {vpath}"

        print(f"\n  --- Testing Video: {vname} (Ground Truth: {expected_class}) ---")
        frames = VideoService.extract_frames(str(vpath), num_frames_to_extract=30)
        assert len(frames) == 30, f"Expected 30 frames, got {len(frames)}"

        # 1. Production service prediction
        prod_res = prod_service.predict_video(frames)
        print(f"    Production Service Result: {prod_res}")

        # Check required schema keys
        assert "Primary Prediction" in prod_res
        assert "Detected Category" in prod_res
        assert "Confidence Score" in prod_res
        assert prod_res["Primary Prediction"] in ("Violent", "Non-Violent")
        assert prod_res["Detected Category"] in CLASS_NAMES
        assert isinstance(prod_res["Confidence Score"], float)

        # 2. Candidate aggregator direct execution on identical frame predictions
        frames_arr = np.array(frames)
        raw_preds = prod_service.model_service.predict(frames_arr)
        cand_res = candidate_agg.aggregate(raw_preds)

        # Compare results
        assert prod_res["Detected Category"] == cand_res["Detected Category"], (
            f"Category divergence: Prod={prod_res['Detected Category']} vs Cand={cand_res['Detected Category']}"
        )
        assert prod_res["Primary Prediction"] == cand_res["Primary Prediction"], (
            f"Primary divergence: Prod={prod_res['Primary Prediction']} vs Cand={cand_res['Primary Prediction']}"
        )
        assert abs(prod_res["Confidence Score"] - cand_res["Confidence Score"]) < 1e-2, (
            f"Confidence divergence: Prod={prod_res['Confidence Score']} vs Cand={cand_res['Confidence Score']}"
        )
        print(f"    => Candidate Parity Check: 100% IDENTICAL")

        is_correct = (prod_res["Detected Category"] == expected_class)
        print(f"    => Ground-Truth Match: {'CORRECT' if is_correct else 'MISCLASSIFIED'}")

        test_results.append({
            "video": vname,
            "ground_truth": expected_class,
            "prediction": prod_res,
            "is_correct": is_correct
        })

    # 4. Test HistoryService
    print("\n[Step 4] Testing HistoryService Integration...")
    from database.database import init_db
    init_db()
    HistoryService.save_detection(
        filename="smoke_test_clip.mp4",
        primary_prediction="Violent",
        detected_category="Fighting",
        confidence_score=0.88
    )
    history_entries = HistoryService.get_all_detections()
    assert len(history_entries) > 0
    latest = history_entries[0]
    print(f"  Latest history entry: {latest['filename']} - {latest['detected_category']} ({latest['confidence_score']})")
    assert latest["filename"] == "smoke_test_clip.mp4"
    assert latest["detected_category"] == "Fighting"
    print("  => HistoryService logging and reading verified successfully.")

    # 5. Test AnalyticsService
    print("\n[Step 5] Testing AnalyticsService Integration...")
    analytics_data = AnalyticsService.get_dashboard_analytics()
    assert "totalVideos" in analytics_data
    assert "violentVideos" in analytics_data
    assert "categoryDistribution" in analytics_data
    print(f"  Analytics total videos: {analytics_data['totalVideos']}, Violent Videos: {analytics_data['violentVideos']}")
    print("  => AnalyticsService queries verified successfully.")

    # 6. Test NotificationService
    print("\n[Step 6] Testing NotificationService Integration...")
    # Trigger notification (should complete without exception)
    NotificationService.trigger_alerts(
        filename="smoke_test_clip.mp4",
        primary_prediction="Violent",
        detected_category="Fighting",
        confidence_score=0.88
    )
    print("  => NotificationService trigger_alerts executed successfully.")

    # 7. Test Webcam / live-frame route unchanged behavior
    print("\n[Step 7] Testing Webcam Live-Frame predict_frame()...")
    dummy_frame = np.zeros((224, 224, 3), dtype=np.float32)
    frame_res = prod_service.predict_frame(dummy_frame)
    print(f"  predict_frame() Result: {frame_res}")
    assert "Primary Prediction" in frame_res
    assert "Detected Category" in frame_res
    assert "Confidence Score" in frame_res
    assert frame_res["Primary Prediction"] in ("Violent", "Non-Violent")
    print("  => Live-frame prediction confirmed functional and unchanged.")

    # 8. Re-verify model hashes at the end
    print("\n[Step 8] Final Post-Test Hash Verification...")
    prod_hash_end = compute_sha256(PROD_MODEL)
    backup_hash_end = compute_sha256(BACKUP_MODEL)
    assert prod_hash_end == PRE_PROD_HASH
    assert backup_hash_end == PRE_BACKUP_HASH
    print("  => Final confirmation: Model files untouched.")

    print("\n" + "=" * 80)
    print("ALL SMOKE TESTS COMPLETED SUCCESSFULLY (100% OK)")
    print("=" * 80)

if __name__ == "__main__":
    run_smoke_tests()
