"""
test_motion_diagnostic.py
=========================
Offline diagnostic script comparing CNN predictions with experimental temporal-motion metrics.
Runs strictly read-only without modifying production code, database, or model weights.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

# Set paths
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

from config import Config
from utils.constants import CLASS_NAMES
from services.model_service import ModelService
from services.video_service import VideoService
from motion_analyzer import TemporalMotionAnalyzer

def main():
    print("=" * 80)
    print("TEMPORAL MOTION ANALYSIS vs. 2D CNN PREDICTIONS")
    print("Isolated Offline Evaluation (VioDetect-CNN)")
    print("=" * 80)

    # Videos to evaluate as specified in the plan
    evaluation_set = [
        # Known Fighting Clips
        {
            "category": "Fighting (Web / YouTube)",
            "label": "Fighting",
            "path": r"D:\Downloads\videoplayback (1).mp4"
        },
        {
            "category": "Fighting (UCF-Crime)",
            "label": "Fighting",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "Fighting" / "Fighting002_x264.mp4")
        },
        # Known Normal Clips (Low / Moderate Motion)
        {
            "category": "Normal (Media2 Street)",
            "label": "NormalVideos",
            "path": str(BACKEND_DIR / "training" / "experiments" / "focused_v1" / "raw" / "NormalVideos" / "Media2.mp4")
        },
        {
            "category": "Normal (UCF-Crime 001)",
            "label": "NormalVideos",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "NormalVideos" / "Normal_Videos001_x264.mp4")
        },
        {
            "category": "Normal (UCF-Crime 002)",
            "label": "NormalVideos",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "NormalVideos" / "Normal_Videos002_x264.mp4")
        },
        {
            "category": "Normal (UCF-Crime 004)",
            "label": "NormalVideos",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "NormalVideos" / "Normal_Videos004_x264.mp4")
        },
        # Known Normal with High / Erratic Movement (Street Traffic / Pedestrians)
        {
            "category": "Normal - High Motion (UCF-Crime 005)",
            "label": "NormalVideos",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "NormalVideos" / "Normal_Videos005_x264.mp4")
        },
        {
            "category": "Normal (UCF-Crime 007)",
            "label": "NormalVideos",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "NormalVideos" / "Normal_Videos007_x264.mp4")
        },
        # Non-Violent High Movement Control (Traffic / Vehicle Movement)
        {
            "category": "High-Motion Control (RoadAccidents)",
            "label": "RoadAccidents",
            "path": str(BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw" / "RoadAccidents" / "RoadAccidents001_x264.mp4")
        }
    ]

    # Initialize model service (read-only singleton)
    print("\nInitializing production ModelService (Full14_v1)...")
    model_service = ModelService()
    analyzer = TemporalMotionAnalyzer(target_width=320, target_height=240, diff_threshold=25)

    fighting_idx = CLASS_NAMES.index("Fighting")
    normal_idx = CLASS_NAMES.index("NormalVideos")
    assault_idx = CLASS_NAMES.index("Assault")

    all_results = []

    print("\nStarting video evaluations...")
    for idx, item in enumerate(evaluation_set):
        vpath = item["path"]
        vname = os.path.basename(vpath)
        print(f"\n[{idx+1}/{len(evaluation_set)}] Evaluating: {item['category']} -> {vname}")

        if not os.path.exists(vpath):
            print(f"  [MISSING] Video file does not exist at path: {vpath}")
            all_results.append({
                "video_name": vname,
                "category": item["category"],
                "status": "MISSING_FILE",
                "path": vpath
            })
            continue

        file_size_mb = round(os.path.getsize(vpath) / (1024 * 1024), 2)

        # 1. CNN Inference (Production method: 30 uniform frames)
        frames = VideoService.extract_frames(vpath, num_frames_to_extract=30)
        frames_array = np.array(frames)
        preds = model_service.predict(frames_array)
        avg_preds = np.mean(preds, axis=0)

        raw_winner_idx = np.argmax(avg_preds)
        raw_winner = CLASS_NAMES[raw_winner_idx]
        raw_conf = float(avg_preds[raw_winner_idx])

        # Production override calculation
        normal_score = float(avg_preds[normal_idx])
        override_active = (raw_winner != "NormalVideos" and normal_score > Config.NORMAL_VIDEO_THRESHOLD_VIDEO)
        final_winner = "NormalVideos" if override_active else raw_winner
        final_conf = normal_score if override_active else raw_conf
        final_primary = "Non-Violent" if final_winner == "NormalVideos" else "Violent"

        fighting_prob = float(avg_preds[fighting_idx])
        assault_prob = float(avg_preds[assault_idx])

        # 2. Temporal Motion Analysis (Consecutive downsampled 320x240 frame pairs)
        motion_stats = analyzer.analyze_video(vpath, max_pairs=100)

        # Compile per-video result
        record = {
            "video_name": vname,
            "category": item["category"],
            "ground_truth": item["label"],
            "size_mb": file_size_mb,
            "duration_sec": motion_stats["duration_sec"],
            "cnn_raw_prediction": raw_winner,
            "cnn_raw_confidence": round(raw_conf * 100, 2),
            "cnn_final_prediction": final_winner,
            "cnn_final_primary": final_primary,
            "cnn_final_confidence": round(final_conf * 100, 2),
            "prob_fighting": round(fighting_prob * 100, 2),
            "prob_normal": round(normal_score * 100, 2),
            "prob_assault": round(assault_prob * 100, 2),
            "motion_mean_energy": motion_stats["mean_motion_energy"],
            "motion_peak_energy": motion_stats["peak_motion_energy"],
            "motion_burstiness_std": motion_stats["temporal_burstiness_std"],
            "motion_active_area_pct": motion_stats["mean_active_area_pct"],
            "spatial_peak_to_mean": motion_stats["spatial_peak_to_mean_ratio"],
            "motion_pattern": motion_stats["motion_pattern"]
        }
        all_results.append(record)

        print(f"  • CNN Result:       {final_primary} [{final_winner}] ({round(final_conf*100, 1)}%) | Fighting prob: {round(fighting_prob*100, 2)}%")
        print(f"  • Motion Energy:    Mean={motion_stats['mean_motion_energy']}, Peak={motion_stats['peak_motion_energy']}")
        print(f"  • Burstiness (std): {motion_stats['temporal_burstiness_std']} | Active Area: {motion_stats['mean_active_area_pct']}%")
        print(f"  • Spatial Pattern:  {motion_stats['motion_pattern']} (peak-to-mean ratio: {motion_stats['spatial_peak_to_mean_ratio']})")

    # Output Comparative Table
    print("\n" + "=" * 110)
    print("COMPARATIVE EVALUATION SUMMARY TABLE")
    print("=" * 110)
    header = f"{'Video Name':<26} | {'Actual':<12} | {'CNN Prediction':<16} | {'Fight %':<7} | {'Mean En':<7} | {'Peak En':<7} | {'Burst_std':<9} | {'Act Area%':<9} | {'Pattern':<16}"
    print(header)
    print("-" * 110)
    for r in all_results:
        if r.get("status") == "MISSING_FILE":
            print(f"{r['video_name']:<26} | MISSING FILE")
            continue
        row = (
            f"{r['video_name']:<26} | "
            f"{r['ground_truth']:<12} | "
            f"{r['cnn_final_prediction']:<16} | "
            f"{r['prob_fighting']:<7.2f} | "
            f"{r['motion_mean_energy']:<7.2f} | "
            f"{r['motion_peak_energy']:<7.2f} | "
            f"{r['motion_burstiness_std']:<8.2f} | "
            f"{r['motion_active_area_pct']:<9.2f} | "
            f"{r['motion_pattern']:<16}"
        )
        print(row)

    # Save evaluation report to JSON
    out_json = SCRIPT_DIR / "temporal_motion_evaluation_report.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n[REPORT SAVED] Full report saved to: {out_json}")

if __name__ == "__main__":
    main()
