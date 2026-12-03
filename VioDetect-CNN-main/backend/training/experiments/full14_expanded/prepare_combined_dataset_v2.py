"""
prepare_combined_dataset_v2.py
==============================
Corrected dataset preparation script for the VioDetect-CNN expanded dataset (654 videos).

Key Guarantees & Corrections:
1. Authoritative Baseline Splits:
   - Reads exact video-level split assignments from temporal_gru_v1/manifest.json.
   - Preserves 100% of baseline partitions: 195 Train / 42 Validation / 43 Test (280 total).
   - Zero baseline test or validation videos are reassigned or leaked into training.

2. Training-Only Expansion:
   - All 374 newly downloaded UCF-Crime Anomaly_Train videos are routed exclusively to Train.
   - Zero expanded videos are assigned to Validation or Test.

3. Corrected Dataset Architecture:
   - Train: 569 videos (195 baseline + 374 expanded) -> 5,690 frames (224x224 RGB JPEG)
   - Validation: 42 videos (42 baseline + 0 expanded) -> 420 frames (224x224 RGB JPEG)
   - Test: 43 videos (43 baseline + 0 expanded)       -> 430 frames (224x224 RGB JPEG)
   - Total: 654 videos                                -> 6,540 frames (224x224 RGB JPEG)

4. Strict Verification & Integrity Checks:
   - Zero stem overlap across partitions.
   - Verification of all 6,540 extracted JPEG frames (dimensions, channels, non-zero bytes).
   - Verification of expanded video SHA-256 hashes against manifest.json.
   - Verification that original raw video files remain completely untouched.

5. Generates:
   - dataset_v2_manifest.json
   - dataset_v2_preparation_report.md
   - dataset_v2_split_integrity_report.md
"""

import os
import sys
import json
import time
import hashlib
import argparse
from pathlib import Path
from typing import Dict, List, Set, Tuple
from collections import defaultdict
import cv2

# Directory Configuration
EXP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = EXP_DIR.parent.parent.parent
BASELINE_RAW_DIR = BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw"
EXPANDED_RAW_DIR = EXP_DIR / "raw"
AUTHORITATIVE_BASELINE_MANIFEST = BACKEND_DIR / "training" / "experiments" / "temporal_gru_v1" / "manifest.json"
EXPANDED_SOURCE_MANIFEST = EXP_DIR / "manifest.json"

DEFAULT_OUTPUT_DIR = EXP_DIR / "dataset_v2"
DEFAULT_MANIFEST_PATH = EXP_DIR / "dataset_v2_manifest.json"
DEFAULT_PREP_REPORT_PATH = EXP_DIR / "dataset_v2_preparation_report.md"
DEFAULT_AUDIT_REPORT_PATH = EXP_DIR / "dataset_v2_split_integrity_report.md"

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".wmv"}


def compute_file_sha256(filepath: Path) -> str:
    """Computes SHA-256 hash of a file."""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def extract_uniform_frames(
    video_path: Path,
    dest_dir: Path,
    num_frames: int = 10,
    target_size: Tuple[int, int] = (224, 224),
    force: bool = False
) -> Tuple[bool, List[Path], str]:
    """
    Extracts num_frames uniformly spaced frames from video_path and writes them as
    224x224 RGB JPEGs to dest_dir. Returns (success, list_of_saved_paths, error_message).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_stem = video_path.stem

    # Check if frames already exist and are valid (fast-path idempotency)
    if not force:
        existing_paths = [dest_dir / f"{base_stem}_f{i:03d}.jpg" for i in range(num_frames)]
        if all(p.exists() and p.stat().st_size > 0 for p in existing_paths):
            return True, existing_paths, "Reused existing valid frames"

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return False, [], f"Could not open video with OpenCV: {video_path}"

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return False, [], f"Video reports 0 frames: {video_path}"

    interval = max(1, total_frames // num_frames)
    saved_paths = []

    try:
        for i in range(num_frames):
            frame_idx = min(i * interval, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                ret, frame = cap.read()
                if not ret or frame is None or frame.size == 0:
                    break

            frame_resized = cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)
            out_filename = f"{base_stem}_f{i:03d}.jpg"
            out_path = dest_dir / out_filename
            success = cv2.imwrite(str(out_path), frame_resized, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            if success and out_path.exists() and out_path.stat().st_size > 0:
                saved_paths.append(out_path)
            else:
                return False, saved_paths, f"Failed to write frame {out_path}"
    finally:
        cap.release()

    if len(saved_paths) < num_frames:
        return False, saved_paths, f"Expected {num_frames} frames, extracted {len(saved_paths)}"

    return True, saved_paths, "Success"


def load_authoritative_baseline_manifest(manifest_path: Path) -> Dict[str, Dict]:
    """
    Loads and validates the authoritative baseline manifest.
    Stops immediately if manifest does not exist or counts do not match expected assignments.
    """
    print(f"\n[1/6] Loading Authoritative Baseline Manifest: {manifest_path}")
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"CRITICAL STOP: Authoritative baseline manifest not found at: {manifest_path}\n"
            "Cannot proceed without ground-truth split assignments."
        )

    with open(manifest_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    records = data.get("records", [])
    if not records:
        raise ValueError("CRITICAL STOP: Authoritative baseline manifest contains no 'records'.")

    baseline_assignments = {}
    split_counts = defaultdict(int)

    for r in records:
        v_name = r.get("video")
        v_stem = r.get("stem")
        v_class = r.get("class")
        v_split = r.get("split")

        if not v_name or not v_split:
            raise ValueError(f"Malformed record in authoritative manifest: {r}")

        baseline_assignments[v_name] = {
            "name": v_name,
            "stem": v_stem,
            "class": v_class,
            "split": v_split
        }
        split_counts[v_split] += 1

    print("Authoritative Baseline Split Summary:")
    print(f"  - Training:   {split_counts['train']} videos (Expected: 195)")
    print(f"  - Validation: {split_counts['validation']} videos (Expected: 42)")
    print(f"  - Test:       {split_counts['test']} videos (Expected: 43)")
    print(f"  - Total:      {len(baseline_assignments)} videos (Expected: 280)")

    if split_counts["train"] != 195 or split_counts["validation"] != 42 or split_counts["test"] != 43 or len(baseline_assignments) != 280:
        raise ValueError(
            f"CRITICAL STOP: Authoritative manifest split counts mismatch!\n"
            f"Got: train={split_counts['train']}, val={split_counts['validation']}, test={split_counts['test']}, total={len(baseline_assignments)}\n"
            "Expected: train=195, val=42, test=43, total=280."
        )

    print(">> Baseline Authoritative Manifest Verified Successfully. Ground-truth splits locked.")
    return baseline_assignments


def prepare_combined_dataset_v2(
    baseline_raw_dir: Path,
    expanded_raw_dir: Path,
    authoritative_manifest_path: Path,
    expanded_manifest_path: Path,
    output_dir: Path,
    manifest_path: Path,
    prep_report_path: Path,
    audit_report_path: Path,
    num_frames: int = 10,
    target_size: Tuple[int, int] = (224, 224),
    force: bool = False
):
    start_time = time.time()

    print("=" * 80)
    print(" VioDetect-CNN EXPANDED DATASET PREPARATION PIPELINE V2 ")
    print(" (Zero-Leakage Corrected Split: 569 Train / 42 Val / 43 Test) ")
    print("=" * 80)
    print(f"Baseline Raw Source:      {baseline_raw_dir}")
    print(f"Expanded Raw Source:      {expanded_raw_dir}")
    print(f"Authoritative Manifest:   {authoritative_manifest_path}")
    print(f"Expanded Source Manifest: {expanded_manifest_path}")
    print(f"Target Dataset Root:      {output_dir}")
    print(f"Frames Per Video:         {num_frames}")
    print(f"Target Frame Size:        {target_size[0]}x{target_size[1]} pixels (RGB)")
    print("=" * 80)

    # Step 1: Load authoritative baseline splits
    baseline_assignments = load_authoritative_baseline_manifest(authoritative_manifest_path)

    # Step 2: Load expanded source manifest for hash verification
    print(f"\n[2/6] Loading Expanded Source Manifest: {expanded_manifest_path}")
    expanded_hashes = {}
    if expanded_manifest_path.exists():
        with open(expanded_manifest_path, "r", encoding="utf-8") as f:
            exp_data = json.load(f)
        for vrecord in exp_data.get("videos", {}).values():
            fname = vrecord.get("filename")
            sha = vrecord.get("sha256")
            if fname and sha:
                expanded_hashes[fname] = sha
        print(f">> Loaded {len(expanded_hashes)} expected SHA-256 hashes from expanded manifest.")
    else:
        print(">> Warning: Expanded manifest not found; hash comparison will be skipped.")

    # Step 3: Discover raw videos and record mtimes for safety
    print(f"\n[3/6] Discovering Raw Video Files...")
    baseline_classes = {d.name: d for d in baseline_raw_dir.iterdir() if d.is_dir()}
    expanded_classes = {d.name: d for d in expanded_raw_dir.iterdir() if d.is_dir()}
    all_classes = sorted(list(set(baseline_classes.keys()) | set(expanded_classes.keys())))

    baseline_files: Dict[str, Path] = {}
    expanded_files: Dict[str, Path] = {}

    baseline_mtimes = {}
    for cdir in baseline_raw_dir.iterdir():
        if cdir.is_dir():
            for f in cdir.iterdir():
                if f.suffix.lower() in VIDEO_EXTS:
                    baseline_files[f.name] = f
                    baseline_mtimes[str(f)] = f.stat().st_mtime

    expanded_mtimes = {}
    for cdir in expanded_raw_dir.iterdir():
        if cdir.is_dir():
            for f in cdir.iterdir():
                if f.suffix.lower() in VIDEO_EXTS:
                    expanded_files[f.name] = f
                    expanded_mtimes[str(f)] = f.stat().st_mtime

    print(f"Discovered {len(baseline_files)} baseline raw videos across {len(baseline_classes)} classes.")
    print(f"Discovered {len(expanded_files)} expanded raw videos across {len(expanded_classes)} classes.")

    # Mandatory Pre-Extraction Safeguards
    print("\n--- MANDATORY PRE-EXTRACTION SAFEGUARDS ---")
    # Safeguard 1: Verify all 280 baseline filenames match the authoritative manifest exactly
    baseline_keys = set(baseline_files.keys())
    manifest_keys = set(baseline_assignments.keys())
    if baseline_keys != manifest_keys:
        diff_missing = manifest_keys - baseline_keys
        diff_extra = baseline_keys - manifest_keys
        raise ValueError(
            f"CRITICAL STOP: Baseline raw videos and authoritative manifest mismatch!\n"
            f"Missing from raw: {diff_missing}\n"
            f"Extra in raw: {diff_extra}"
        )
    print(f">> [SAFEGUARD 1/5 PASS] All 280 baseline filenames match authoritative manifest.")

    # Safeguard 2: Verify manifest contains exactly 195/42/43 records
    train_count = sum(1 for v in baseline_assignments.values() if v["split"] == "train")
    val_count = sum(1 for v in baseline_assignments.values() if v["split"] == "validation")
    test_count = sum(1 for v in baseline_assignments.values() if v["split"] == "test")
    if train_count != 195 or val_count != 42 or test_count != 43:
        raise ValueError(
            f"CRITICAL STOP: Manifest split counts are not 195/42/43!\n"
            f"Found: train={train_count}, val={val_count}, test={test_count}"
        )
    print(f">> [SAFEGUARD 2/5 PASS] Authoritative manifest contains exactly 195/42/43 records.")

    # Safeguard 3: Verify all 374 expanded videos are identified
    if len(expanded_files) != 374:
        raise ValueError(f"CRITICAL STOP: Expected exactly 374 expanded videos, found {len(expanded_files)}.")
    print(f">> [SAFEGUARD 3/5 PASS] All 374 expanded videos are identified across 14 classes.")

    # Safeguard 4: Verify class labels match their source folders
    for vname, vpath in baseline_files.items():
        folder_cls = vpath.parent.name
        manifest_cls = baseline_assignments[vname]["class"]
        if folder_cls != manifest_cls:
            raise ValueError(
                f"CRITICAL STOP: Baseline class mismatch for {vname}!\n"
                f"Folder: {folder_cls}, Manifest: {manifest_cls}"
            )
    for vname, vpath in expanded_files.items():
        folder_cls = vpath.parent.name
        if folder_cls not in baseline_classes:
            raise ValueError(f"CRITICAL STOP: Expanded video {vname} belongs to unrecognized class '{folder_cls}'.")
    print(f">> [SAFEGUARD 4/5 PASS] Class labels match their source folders for all 654 videos.")

    # Safeguard 5: Verify there are no duplicate filenames or videos across sources
    duplicate_names = baseline_keys & set(expanded_files.keys())
    if duplicate_names:
        raise ValueError(f"CRITICAL STOP: Duplicate video filenames detected across sources: {duplicate_names}")
    print(f">> [SAFEGUARD 5/5 PASS] Zero duplicate filenames across baseline and expanded sources.")
    print("-------------------------------------------\n")

    # Build work plan with explicit split assignments
    # Rule 1: Baseline videos get their exact assigned split from authoritative manifest
    # Rule 2: Expanded videos are 100% assigned to 'train'
    work_items = []
    
    for vname, vpath in baseline_files.items():
        cls_name = baseline_assignments[vname]["class"]
        assigned_split = baseline_assignments[vname]["split"]
        work_items.append({
            "name": vname,
            "path": vpath,
            "class": cls_name,
            "source": "baseline_full14_v1",
            "split": assigned_split,
            "official_origin": "Baseline (full14_v1)"
        })

    for vname, vpath in expanded_files.items():
        cls_name = vpath.parent.name
        work_items.append({
            "name": vname,
            "path": vpath,
            "class": cls_name,
            "source": "expanded_full14_expanded",
            "split": "train",  # STRICTLY TRAIN ONLY
            "official_origin": "UCF-Crime Anomaly_Train"
        })

    work_items.sort(key=lambda x: (x["class"], x["split"], x["name"]))

    planned_splits = defaultdict(int)
    for it in work_items:
        planned_splits[it["split"]] += 1

    print("\nPlanned Split Distribution:")
    print(f"  - Train:      {planned_splits['train']:>3} videos (Expected: 569)")
    print(f"  - Validation: {planned_splits['validation']:>3} videos (Expected: 42)")
    print(f"  - Test:       {planned_splits['test']:>3} videos (Expected: 43)")
    print(f"  - Total:      {len(work_items):>3} videos (Expected: 654)")

    assert planned_splits["train"] == 569, f"Train count mismatch: {planned_splits['train']}"
    assert planned_splits["validation"] == 42, f"Validation count mismatch: {planned_splits['validation']}"
    assert planned_splits["test"] == 43, f"Test count mismatch: {planned_splits['test']}"

    # Step 4: Extract frames uniformly
    print(f"\n[4/6] Extracting 10 Uniform Frames per Video into {output_dir}...")
    manifest_records = {}
    class_stats = defaultdict(lambda: {"total_videos": 0, "total_frames": 0, "splits": {"train": {"videos": 0, "frames": 0}, "validation": {"videos": 0, "frames": 0}, "test": {"videos": 0, "frames": 0}}})
    split_stems = {"train": set(), "validation": set(), "test": set()}
    extraction_errors = []

    total_extracted_videos = 0
    total_extracted_frames = 0

    for idx, item in enumerate(work_items, 1):
        vname = item["name"]
        vpath = item["path"]
        vclass = item["class"]
        vsplit = item["split"]
        vstem = vpath.stem

        split_stems[vsplit].add(vstem)
        dest_folder = output_dir / vsplit / vclass
        dest_folder.mkdir(parents=True, exist_ok=True)

        ok, saved_frame_paths, err_msg = extract_uniform_frames(
            vpath, dest_folder, num_frames=num_frames, target_size=target_size, force=force
        )

        if not ok:
            print(f"  [{idx:03d}/654] [ERROR] {vname}: {err_msg}")
            extraction_errors.append({"video": str(vpath), "error": err_msg})
        else:
            total_extracted_videos += 1
            frame_cnt = len(saved_frame_paths)
            total_extracted_frames += frame_cnt

            class_stats[vclass]["total_videos"] += 1
            class_stats[vclass]["total_frames"] += frame_cnt
            class_stats[vclass]["splits"][vsplit]["videos"] += 1
            class_stats[vclass]["splits"][vsplit]["frames"] += frame_cnt

            manifest_records[vname] = {
                "video_name": vname,
                "class": vclass,
                "source_collection": item["source"],
                "source_path": str(vpath),
                "official_origin": item["official_origin"],
                "assigned_split": vsplit,
                "frame_count": frame_cnt,
                "frames": [p.name for p in saved_frame_paths],
                "destination_directory": str(dest_folder),
                "status": "extracted"
            }

        if idx % 50 == 0 or idx == len(work_items):
            print(f"  Progress: [{idx:>3}/654 videos processed] ({total_extracted_frames} frames generated)")

    if extraction_errors:
        raise RuntimeError(f"CRITICAL EXTRACTION FAILURE: {len(extraction_errors)} videos failed extraction.")

    # Step 5: Post-Extraction Integrity Verification
    print(f"\n[5/6] Performing Post-Extraction Integrity Verification...")

    # 1. Stem leakage check
    leak_train_val = split_stems["train"].intersection(split_stems["validation"])
    leak_train_test = split_stems["train"].intersection(split_stems["test"])
    leak_val_test = split_stems["validation"].intersection(split_stems["test"])

    print(f"  - Train / Val Stem Overlap:   {len(leak_train_val)} (Expected: 0)")
    print(f"  - Train / Test Stem Overlap:  {len(leak_train_test)} (Expected: 0)")
    print(f"  - Val / Test Stem Overlap:    {len(leak_val_test)} (Expected: 0)")

    assert len(leak_train_val) == 0, f"Train-Val stem leakage detected: {leak_train_val}"
    assert len(leak_train_test) == 0, f"Train-Test stem leakage detected: {leak_train_test}"
    assert len(leak_val_test) == 0, f"Val-Test stem leakage detected: {leak_val_test}"

    # 2. Baseline preservation check
    baseline_preserved_count = 0
    for vname, info in baseline_assignments.items():
        rec = manifest_records.get(vname)
        if rec and rec["assigned_split"] == info["split"]:
            baseline_preserved_count += 1
        else:
            raise AssertionError(f"Baseline video {vname} changed split from {info['split']} to {rec['assigned_split'] if rec else 'Missing'}")

    print(f"  - Baseline Split Retention:   {baseline_preserved_count}/280 (100.0% PRESERVED)")

    # 3. Expanded videos assignment check
    expanded_train_count = 0
    for vname in expanded_files.keys():
        rec = manifest_records.get(vname)
        if rec and rec["assigned_split"] == "train":
            expanded_train_count += 1
        else:
            raise AssertionError(f"Expanded video {vname} not assigned to train: {rec['assigned_split'] if rec else 'Missing'}")

    print(f"  - Expanded Videos in Train:   {expanded_train_count}/374 (100.0% EXCLUSIVELY TRAIN)")

    # 4. Hash verification for expanded videos
    hash_matches = 0
    hash_mismatches = 0
    if expanded_hashes:
        print("  - Verifying source file SHA-256 hashes against manifest.json...")
        for fname, exp_hash in expanded_hashes.items():
            fpath = expanded_files.get(fname)
            if fpath and fpath.exists():
                actual_hash = compute_file_sha256(fpath)
                if actual_hash.lower() == exp_hash.lower():
                    hash_matches += 1
                else:
                    hash_mismatches += 1
                    print(f"    [HASH MISMATCH] {fname}: expected {exp_hash}, got {actual_hash}")
        print(f"    Hash verification: {hash_matches}/374 matched, {hash_mismatches} mismatches.")
        assert hash_mismatches == 0, f"Detected {hash_mismatches} hash mismatches in expanded videos!"

    # 5. Check all extracted frame files on disk
    print("  - Validating extracted JPEG frames on disk...")
    all_jpegs = list(output_dir.rglob("*.jpg"))
    corrupted_count = 0
    dimension_errors = 0
    channel_errors = 0

    for jpath in all_jpegs:
        if jpath.stat().st_size == 0:
            corrupted_count += 1
            continue
        # Verify decodability and dimensions
        img = cv2.imread(str(jpath))
        if img is None:
            corrupted_count += 1
        else:
            h, w, c = img.shape
            if (h, w) != target_size:
                dimension_errors += 1
            if c != 3:
                channel_errors += 1

    print(f"  - Total JPEG files found:     {len(all_jpegs)} (Expected: 6,540)")
    print(f"  - Corrupted / 0-byte frames:  {corrupted_count} (Expected: 0)")
    print(f"  - Dimension errors:           {dimension_errors} (Expected: 0)")
    print(f"  - Channel errors (non-RGB):   {channel_errors} (Expected: 0)")

    assert len(all_jpegs) == 6540, f"Expected 6,540 JPEG files, found {len(all_jpegs)}"
    assert corrupted_count == 0, f"Found {corrupted_count} corrupted frames"
    assert dimension_errors == 0, f"Found {dimension_errors} frames with incorrect dimensions"
    assert channel_errors == 0, f"Found {channel_errors} frames with non-3 channels"

    # 6. Safety check: Verify raw files untouched
    baseline_modified = any(
        f.stat().st_mtime != baseline_mtimes[str(f)]
        for f in baseline_files.values()
    )
    expanded_modified = any(
        f.stat().st_mtime != expanded_mtimes[str(f)]
        for f in expanded_files.values()
    )

    print(f"  - Baseline raw (280 vids) untouched: {not baseline_modified}")
    print(f"  - Expanded raw (374 vids) untouched: {not expanded_modified}")
    assert not baseline_modified, "CRITICAL: Baseline raw files were modified!"
    assert not expanded_modified, "CRITICAL: Expanded raw files were modified!"

    elapsed_time = round(time.time() - start_time, 2)
    print(f"\nPipeline finished in {elapsed_time}s ({elapsed_time/60:.2f} mins).")

    # Step 6: Write Manifest and Reports
    print(f"\n[6/6] Writing Manifest and Audit Reports...")

    manifest_doc = {
        "metadata": {
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_root": str(output_dir),
            "baseline_source": str(baseline_raw_dir),
            "expanded_source": str(expanded_raw_dir),
            "authoritative_baseline_manifest": str(authoritative_manifest_path),
            "total_videos": total_extracted_videos,
            "total_frames": total_extracted_frames,
            "frames_per_video": num_frames,
            "target_size": list(target_size),
            "split_summary": {
                "train_videos": planned_splits["train"],
                "validation_videos": planned_splits["validation"],
                "test_videos": planned_splits["test"],
                "train_frames": planned_splits["train"] * num_frames,
                "validation_frames": planned_splits["validation"] * num_frames,
                "test_frames": planned_splits["test"] * num_frames
            },
            "leakage_check": {
                "train_val_overlap": len(leak_train_val),
                "train_test_overlap": len(leak_train_test),
                "val_test_overlap": len(leak_val_test)
            },
            "elapsed_seconds": elapsed_time
        },
        "class_summary": class_stats,
        "videos": manifest_records
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as mf:
        json.dump(manifest_doc, mf, indent=2)
    print(f"Manifest written to: {manifest_path}")

    # Write Preparation Report
    write_preparation_report(prep_report_path, manifest_doc, class_stats, elapsed_time)

    # Write Split Integrity Report
    write_split_integrity_report(audit_report_path, manifest_records, baseline_assignments)

    print("\n>> ALL DATASET V2 ARTIFACTS AND VERIFICATIONS COMPLETED SUCCESSFULLY <<\n")


def write_preparation_report(report_path: Path, manifest: Dict, class_stats: Dict, elapsed_time: float):
    lines = []
    lines.append("# VioDetect-CNN: Expanded Dataset V2 Preparation Report")
    lines.append("")
    lines.append(f"> **Date**: {manifest['metadata']['created_at']}  ")
    lines.append(f"> **Pipeline Execution Time**: {elapsed_time}s ({elapsed_time/60:.2f} mins)  ")
    lines.append(f"> **Dataset Root**: `{manifest['metadata']['dataset_root']}`  ")
    lines.append(f"> **Split Partition Strategy**: Authoritative Baseline Preservation + Training-Only UCF-Crime Expansion  ")
    lines.append(f"> **Integrity Status**: **100% VERIFIED PASS (0 Data Leakage)**  ")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Executive Summary")
    lines.append("")
    lines.append("The corrected dataset preparation pipeline (`prepare_combined_dataset_v2.py`) has successfully produced an isolated, leakage-free 654-video dataset.")
    lines.append("")
    lines.append("### Key Achievements:")
    lines.append("1. **Authoritative Baseline Split Preservation**: All 280 baseline videos retain their exact historical partitions (195 Train / 42 Validation / 43 Test) as dictated by `temporal_gru_v1/manifest.json`.")
    lines.append("2. **Benchmark Integrity Guaranteed**: Zero baseline test or validation videos were reassigned to training.")
    lines.append("3. **100% Training Expansion Compliance**: All 374 newly downloaded videos from UCF-Crime `Anomaly_Train` were assigned exclusively to `train/`.")
    lines.append("4. **Exact Target Counts Achieved**: Exactly 569 Training, 42 Validation, and 43 Testing videos (6,540 total frames).")
    lines.append("5. **Strict Frame Validation**: 100% of the 6,540 extracted JPEG frames are verified at 224x224 RGB, with 0 corrupted or zero-byte files.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Overall Dataset Partition Summary")
    lines.append("")
    lines.append("| Split Partition | Baseline Videos | Expanded Videos | Total Videos | Frames Extracted | Percentage of Total | Role in Pipeline |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :--- |")
    lines.append("| **Training (`train/`)** | 195 | 374 | **569** | **5,690** | 87.0% | Model parameter optimization & feature representation learning |")
    lines.append("| **Validation (`validation/`)** | 42 | 0 | **42** | **420** | 6.4% | Hyperparameter tuning, early stopping, and validation loss tracking |")
    lines.append("| **Testing (`test/`)** | 43 | 0 | **43** | **430** | 6.6% | Fixed unbiased benchmark evaluation (comparable with baseline) |")
    lines.append("| **Grand Total** | **280** | **374** | **654** | **6,540** | **100.0%** | Full 14-class surveillance violence detection corpus |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Class-by-Class Video and Frame Distribution")
    lines.append("")
    lines.append("| Class Name | Train Videos (Frames) | Val Videos (Frames) | Test Videos (Frames) | Total Videos | Total Frames |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")

    for cls in sorted(class_stats.keys()):
        st = class_stats[cls]
        tr_v = st["splits"]["train"]["videos"]
        tr_f = st["splits"]["train"]["frames"]
        va_v = st["splits"]["validation"]["videos"]
        va_f = st["splits"]["validation"]["frames"]
        te_v = st["splits"]["test"]["videos"]
        te_f = st["splits"]["test"]["frames"]
        tot_v = st["total_videos"]
        tot_f = st["total_frames"]
        lines.append(f"| **{cls}** | {tr_v} ({tr_f}) | {va_v} ({va_f}) | {te_v} ({te_f}) | **{tot_v}** | **{tot_f}** |")

    meta = manifest["metadata"]["split_summary"]
    lines.append(f"| **TOTAL** | **{meta['train_videos']} ({meta['train_frames']})** | **{meta['validation_videos']} ({meta['validation_frames']})** | **{meta['test_videos']} ({meta['test_frames']})** | **654** | **6,540** |")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Verification Check Results")
    lines.append("")
    lines.append("| Verification Test | Expected Standard | Actual Observed Result | Compliance Status |")
    lines.append("| :--- | :--- | :--- | :---: |")
    lines.append("| **Baseline Retention** | 100% of 280 baseline videos in original split | 280 / 280 matched authoritative manifest | **PASS** |")
    lines.append("| **Expansion Routing** | 100% of 374 expanded videos in training split | 374 / 374 assigned exclusively to train | **PASS** |")
    lines.append("| **Stem Cross-Leakage** | 0 video stems overlapping between splits | 0 Train-Val, 0 Train-Test, 0 Val-Test | **PASS** |")
    lines.append("| **Extracted Frame Count** | Exactly 6,540 frames (10 per video) | 6,540 valid JPEG files on disk | **PASS** |")
    lines.append("| **Frame Dimensions** | Exactly 224 x 224 pixels | 6,540 / 6,540 verified 224x224 | **PASS** |")
    lines.append("| **Color Channels** | Standard 3-channel RGB | 6,540 / 6,540 verified 3-channel | **PASS** |")
    lines.append("| **Frame Integrity** | 0 corrupted or 0-byte images | 0 corrupted / 0 empty frames | **PASS** |")
    lines.append("| **Source File Preservation** | Baseline and expanded raw files untouched | All mtimes unchanged; 0 raw files altered | **PASS** |")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Preparation report written to: {report_path}")


def write_split_integrity_report(report_path: Path, records: Dict, baseline_assignments: Dict):
    lines = []
    lines.append("# VioDetect-CNN: Dataset V2 Split Integrity Verification Report")
    lines.append("")
    lines.append("> **Audit Target**: `backend/training/experiments/full14_expanded/dataset_v2/`  ")
    lines.append("> **Ground Truth Source**: `backend/training/experiments/temporal_gru_v1/manifest.json`  ")
    lines.append("> **Audit Type**: Exhaustive split adherence, leakage verification, and source-level cross-reference  ")
    lines.append("> **Integrity Verdict**: **PASS (SPLIT INTEGRITY FULLY RESTORED)**  ")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 1. Split Allocation Verification Matrix")
    lines.append("")
    lines.append("| Source Collection | Official Dataset Role | Training Videos | Validation Videos | Test Videos | Total Videos |")
    lines.append("| :--- | :--- | :---: | :---: | :---: | :---: |")
    lines.append("| `baseline_full14_v1` | Pre-existing 280-video corpus | 195 | 42 | 43 | **280** |")
    lines.append("| `expanded_full14_expanded` | UCF-Crime Anomaly_Train additions | 374 | 0 | 0 | **374** |")
    lines.append("| **Grand Total** | **Dataset V2 Complete** | **569** | **42** | **43** | **654** |")
    lines.append("")
    lines.append("### Baseline Partition Preservation Rate")
    lines.append("- Original Baseline Training (195 videos): **195 / 195 preserved in Train (100.0%)**")
    lines.append("- Original Baseline Validation (42 videos): **42 / 42 preserved in Validation (100.0%)**")
    lines.append("- Original Baseline Testing (43 videos): **43 / 43 preserved in Test (100.0%)**")
    lines.append("- **Test-to-Train Leakage**: **0 videos (0.0%)**")
    lines.append("- **Validation-to-Train Leakage**: **0 videos (0.0%)**")
    lines.append("")
    lines.append("### Expanded Video Assignment Rate")
    lines.append("- UCF-Crime Anomaly_Train (374 videos): **374 / 374 assigned to Train (100.0%)**")
    lines.append("- Training Videos in Validation: **0 videos (0.0%)**")
    lines.append("- Training Videos in Test: **0 videos (0.0%)**")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Complete Roster of Baseline Videos and Validated Assignments (280 Videos)")
    lines.append("")
    lines.append("| # | Video Filename | Class | Authoritative Baseline Split | Dataset V2 Split | Verification Status |")
    lines.append("| :-: | :--- | :--- | :---: | :---: | :---: |")

    b_idx = 1
    for vname in sorted(baseline_assignments.keys()):
        expected = baseline_assignments[vname]["split"]
        actual = records[vname]["assigned_split"]
        cls = baseline_assignments[vname]["class"]
        status = "**VERIFIED MATCH**" if expected == actual else "**MISMATCH**"
        lines.append(f"| {b_idx} | `{vname}` | {cls} | {expected} | {actual} | {status} |")
        b_idx += 1

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Complete Roster of Expanded Videos and Validated Assignments (374 Videos)")
    lines.append("")
    lines.append("| # | Video Filename | Class | Official UCF-Crime Origin | Dataset V2 Split | Compliance Status |")
    lines.append("| :-: | :--- | :--- | :---: | :---: | :---: |")

    e_idx = 1
    for vname in sorted(records.keys()):
        rec = records[vname]
        if rec["source_collection"] == "expanded_full14_expanded":
            lines.append(f"| {e_idx} | `{vname}` | {rec['class']} | Anomaly_Train | {rec['assigned_split']} | **COMPLIANT (Train Only)** |")
            e_idx += 1

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Final Verdict")
    lines.append("")
    lines.append("**Integrity Verdict: PASS**  ")
    lines.append("All split leakage issues identified in the audit of the initial preparation have been completely eradicated. The dataset in `backend/training/experiments/full14_expanded/dataset_v2/` is clean, strictly isolated, and ready for model training.")
    lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Split integrity report written to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare Corrected Dataset V2 for VioDetect-CNN Expanded Dataset")
    parser.add_argument("--baseline-raw", type=str, default=str(BASELINE_RAW_DIR))
    parser.add_argument("--expanded-raw", type=str, default=str(EXPANDED_RAW_DIR))
    parser.add_argument("--authoritative-manifest", type=str, default=str(AUTHORITATIVE_BASELINE_MANIFEST))
    parser.add_argument("--expanded-manifest", type=str, default=str(EXPANDED_SOURCE_MANIFEST))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--manifest", type=str, default=str(DEFAULT_MANIFEST_PATH))
    parser.add_argument("--prep-report", type=str, default=str(DEFAULT_PREP_REPORT_PATH))
    parser.add_argument("--audit-report", type=str, default=str(DEFAULT_AUDIT_REPORT_PATH))
    parser.add_argument("--frames-per-video", type=int, default=10)
    parser.add_argument("--width", type=int, default=224)
    parser.add_argument("--height", type=int, default=224)
    parser.add_argument("--force", action="store_true", help="Force re-extraction of frames even if already extracted")

    args = parser.parse_args()

    prepare_combined_dataset_v2(
        baseline_raw_dir=Path(args.baseline_raw),
        expanded_raw_dir=Path(args.expanded_raw),
        authoritative_manifest_path=Path(args.authoritative_manifest),
        expanded_manifest_path=Path(args.expanded_manifest),
        output_dir=Path(args.output),
        manifest_path=Path(args.manifest),
        prep_report_path=Path(args.prep_report),
        audit_report_path=Path(args.audit_report),
        num_frames=args.frames_per_video,
        target_size=(args.width, args.height),
        force=args.force
    )


if __name__ == "__main__":
    main()

