"""
Audit script for Motion Sampling Quality Audit V1.
Computes statistical metrics, per-class fallbacks, temporal distributions,
verifies all 6,110 images on disk, and investigates spatial std dev weighting on lighting/camera motion.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from collections import defaultdict

def run_quality_audit():
    repo_root = Path("D:/kiran/VioDetect-CNN-main/VioDetect-CNN-main")
    exp_dir = repo_root / "backend/training/experiments/full14_expanded/motion_sampling_v1"
    manifest_path = exp_dir / "motion_sampling_manifest.json"
    dataset_dir = exp_dir / "dataset_motion"

    print("Loading manifest:", manifest_path)
    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data["records"]
    classes = data["classes"]
    print(f"Loaded {len(records)} records across {len(classes)} classes.")

    # 1. Dataset Integrity Checks
    print("\n--- 1. DATASET INTEGRITY VERIFICATION ---")
    train_records = [r for r in records if r["split"] == "train"]
    val_records = [r for r in records if r["split"] == "val"]
    test_records = [r for r in records if r["split"] == "test"]

    print(f"Train videos count: {len(train_records)} (Expected: 569)")
    print(f"Val videos count:   {len(val_records)} (Expected: 42)")
    print(f"Test videos count:  {len(test_records)} (Expected: 0)")

    train_vids = {r["video"] for r in train_records}
    val_vids = {r["video"] for r in val_records}
    overlap = train_vids.intersection(val_vids)
    print(f"Split overlap count: {len(overlap)} (Expected: 0)")

    # Verify every image file on disk
    print("\nVerifying all saved frame images on disk...")
    corrupted_images = []
    missing_images = []
    shape_mismatches = []
    total_images_checked = 0

    for r in records:
        for rel_path in r["saved_frames"]:
            img_path = repo_root / rel_path
            total_images_checked += 1
            if not img_path.exists():
                missing_images.append(str(rel_path))
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                corrupted_images.append(str(rel_path))
            elif img.shape != (224, 224, 3):
                shape_mismatches.append((str(rel_path), img.shape))

    print(f"Total images checked: {total_images_checked} (Expected: 6,110)")
    print(f"Missing images: {len(missing_images)}")
    print(f"Corrupted images: {len(corrupted_images)}")
    print(f"Shape mismatches: {len(shape_mismatches)}")

    # 2. Sampling Statistics
    print("\n--- 2. SAMPLING STATISTICS ---")
    videos_with_fallbacks = 0
    videos_full_motion = 0
    total_motion_frames = 0
    total_fallback_frames = 0
    total_anchor_frames = 0

    class_stats = defaultdict(lambda: {
        "total_videos": 0,
        "videos_with_fallback": 0,
        "motion_peaks_total": 0,
        "fallbacks_total": 0,
        "anchors_total": 0,
        "inter_motion_distances": [],
        "rel_positions": []
    })

    all_inter_motion_distances = []
    all_rel_positions = []
    decile_bins = [0] * 10  # 0.0-0.1, 0.1-0.2, ..., 0.9-1.0

    for r in records:
        c = r["class"]
        meta = r["selection_metadata"]
        sel_types = meta.get("selected_types", [])
        indices = r["selected_indices"]
        total_f = max(1, r["total_frames"])
        peaks_found = meta.get("motion_peaks_found", 0)
        fallbacks_added = meta.get("fallback_frames_added", 0)
        anchors_used = meta.get("uniform_anchors_used", 0)

        class_stats[c]["total_videos"] += 1
        class_stats[c]["motion_peaks_total"] += peaks_found
        class_stats[c]["fallbacks_total"] += fallbacks_added
        class_stats[c]["anchors_total"] += anchors_used
        total_motion_frames += peaks_found
        total_fallback_frames += fallbacks_added
        total_anchor_frames += anchors_used

        if fallbacks_added > 0:
            videos_with_fallbacks += 1
            class_stats[c]["videos_with_fallback"] += 1
        else:
            videos_full_motion += 1

        # Identify motion peak indices
        motion_indices = [idx for idx, t in zip(indices, sel_types) if "motion" in t]
        if len(motion_indices) >= 2:
            dists = [motion_indices[i+1] - motion_indices[i] for i in range(len(motion_indices)-1)]
            all_inter_motion_distances.extend(dists)
            class_stats[c]["inter_motion_distances"].extend(dists)

        # Relative temporal positions of all selected frames
        for idx in indices:
            rel_pos = idx / (total_f - 1) if total_f > 1 else 0.0
            all_rel_positions.append(rel_pos)
            class_stats[c]["rel_positions"].append(rel_pos)
            bin_idx = min(9, int(rel_pos * 10))
            decile_bins[bin_idx] += 1

    overall_fallback_pct = (videos_with_fallbacks / len(records)) * 100
    avg_motion_frames = total_motion_frames / len(records)
    avg_inter_dist = np.mean(all_inter_motion_distances) if all_inter_motion_distances else 0.0
    median_inter_dist = np.median(all_inter_motion_distances) if all_inter_motion_distances else 0.0

    print(f"Total videos using full 7 motion peaks (zero fallbacks): {videos_full_motion} ({videos_full_motion/len(records)*100:.2f}%)")
    print(f"Total videos using fallback sampling: {videos_with_fallbacks} ({overall_fallback_pct:.2f}%)")
    print(f"Average motion-selected frames per video: {avg_motion_frames:.2f} / 7.00")
    print(f"Average temporal distance between motion peaks: {avg_inter_dist:.1f} frames (Median: {median_inter_dist:.1f} frames)")

    print("\nPer-Class Fallback and Motion Statistics:")
    per_class_summary = {}
    for c in classes:
        st = class_stats[c]
        v_tot = st["total_videos"]
        fb_vids = st["videos_with_fallback"]
        fb_pct = (fb_vids / v_tot) * 100 if v_tot > 0 else 0
        avg_m = st["motion_peaks_total"] / v_tot if v_tot > 0 else 0
        avg_d = np.mean(st["inter_motion_distances"]) if st["inter_motion_distances"] else 0.0
        per_class_summary[c] = {
            "total_videos": v_tot,
            "videos_with_fallback": fb_vids,
            "fallback_pct": round(fb_pct, 2),
            "avg_motion_frames": round(avg_m, 2),
            "avg_inter_distance": round(avg_d, 1)
        }
        print(f"  {c:15s} | Videos: {v_tot:2d} | Fallback Vids: {fb_vids:2d} ({fb_pct:5.1f}%) | Avg Motion Frames: {avg_m:.2f} | Avg Distance: {avg_d:6.1f}f")

    # 3. Investigation of Spatial Standard Deviation Weighting
    print("\n--- 3. INVESTIGATION: LIGHTING SHIFTS & CAMERA MOTION SUPPRESSION ---")
    # Let's find specific video examples where camera moves or lighting changes.
    # In Normal_Videos and Vandalism, there are often camera pans or lighting changes.
    # We can test synthetic and real clips to compute raw mean diff vs spatial std diff!
    test_video_candidates = [
        ("NormalVideos", "Normal_Videos008_x264.mp4"),
        ("Explosion", "Explosion016_x264.mp4"),
        ("Fighting", "Fighting004_x264.mp4"),
        ("RoadAccidents", "RoadAccidents008_x264.mp4")
    ]
    investigation_results = []

    for cname, vname in test_video_candidates:
        cand_path = None
        for r in records:
            if r["video"] == vname:
                cand_path = repo_root / "backend/training/experiments"
                # Find path in baseline raw
                p1 = repo_root / "backend/training/experiments/full14_v1/raw" / cname / vname
                p2 = repo_root / "backend/training/experiments/full14_expanded/raw" / cname / vname
                cand_path = p1 if p1.exists() else p2
                break

        if not cand_path or not cand_path.exists():
            continue

        cap = cv2.VideoCapture(str(cand_path))
        raw_means = []
        spatial_stds = []
        frames_tested = 0
        ret, prev = cap.read()
        if ret and prev is not None:
            prev_gray = cv2.cvtColor(cv2.resize(prev, (64, 64)), cv2.COLOR_BGR2GRAY)
            while frames_tested < 300:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                curr_gray = cv2.cvtColor(cv2.resize(frame, (64, 64)), cv2.COLOR_BGR2GRAY)
                diff = cv2.absdiff(curr_gray, prev_gray)
                raw_means.append(float(np.mean(diff)))
                spatial_stds.append(float(np.std(diff)))
                prev_gray = curr_gray
                frames_tested += 1
        cap.release()

        raw_means = np.array(raw_means)
        spatial_stds = np.array(spatial_stds)

        # Correlation between raw mean difference and spatial standard deviation
        corr = np.corrcoef(raw_means, spatial_stds)[0, 1] if len(raw_means) > 1 else 0.0
        # Ratio of std to mean (coefficient of variation of the difference field)
        cv_ratio = np.mean(spatial_stds / (raw_means + 1e-6))

        investigation_results.append({
            "video": vname,
            "class": cname,
            "frames_analyzed": frames_tested,
            "mean_raw_diff": round(float(np.mean(raw_means)), 3),
            "mean_spatial_std": round(float(np.mean(spatial_stds)), 3),
            "correlation": round(float(corr), 3),
            "cv_ratio": round(float(cv_ratio), 3),
            "max_raw_diff": round(float(np.max(raw_means)), 3),
            "max_spatial_std": round(float(np.max(spatial_stds)), 3)
        })

    # Test synthetic global illumination change vs localized violent action
    print("\nRunning synthetic contrast benchmark: Global Flash vs Localized Explosion...")
    base_img = np.ones((64, 64), dtype=np.uint8) * 100

    # Scenario A: Uniform flash (+50 to every pixel, e.g. lighting change / auto-exposure)
    flash_img = np.clip(base_img.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    diff_flash = cv2.absdiff(flash_img, base_img)
    flash_mean = float(np.mean(diff_flash))
    flash_std = float(np.std(diff_flash))

    # Scenario B: Localized explosion (15x15 pixel region explodes with +180 intensity, background static)
    action_img = base_img.copy()
    action_img[25:40, 25:40] = 255
    diff_action = cv2.absdiff(action_img, base_img)
    action_mean = float(np.mean(diff_action))
    action_std = float(np.std(diff_action))

    synthetic_results = {
        "uniform_flash": {
            "mean_diff": round(flash_mean, 2),
            "spatial_std": round(flash_std, 2),
            "ratio_std_to_mean": round(flash_std / (flash_mean + 1e-6), 4)
        },
        "localized_action": {
            "mean_diff": round(action_mean, 2),
            "spatial_std": round(action_std, 2),
            "ratio_std_to_mean": round(action_std / (action_mean + 1e-6), 4)
        }
    }
    print("Synthetic Global Flash:       Mean Diff =", flash_mean, " | Spatial Std =", flash_std)
    print("Synthetic Localized Action:   Mean Diff =", action_mean, " | Spatial Std =", action_std)

    # Save metrics JSON for markdown builder
    audit_payload = {
        "total_videos": len(records),
        "train_videos": len(train_records),
        "val_videos": len(val_records),
        "test_videos": len(test_records),
        "total_images_checked": total_images_checked,
        "corrupted_images": len(corrupted_images),
        "missing_images": len(missing_images),
        "shape_mismatches": len(shape_mismatches),
        "videos_full_motion": videos_full_motion,
        "videos_with_fallbacks": videos_with_fallbacks,
        "overall_fallback_pct": round(overall_fallback_pct, 2),
        "avg_motion_frames": round(avg_motion_frames, 2),
        "avg_inter_dist": round(avg_inter_dist, 1),
        "median_inter_dist": round(median_inter_dist, 1),
        "decile_bins": decile_bins,
        "per_class_summary": per_class_summary,
        "investigation_results": investigation_results,
        "synthetic_results": synthetic_results
    }

    out_json = exp_dir / "quality_audit_metrics.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(audit_payload, f, indent=2)
    print(f"\nAudit metrics written: {out_json}")

if __name__ == "__main__":
    run_quality_audit()

