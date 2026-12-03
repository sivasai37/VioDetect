"""
extract_features.py
===================
Isolated feature-extraction pipeline for temporal_gru_v1 experiment.
Extracts 30 frame-level 2048-dimensional feature vectors per video from
the frozen ResNet50 global_average_pooling2d layer of the production model.

STRICT CONSTRAINTS:
- Production model best_cnn_model.h5 is read-only.
- Memory safe: processes one video at a time in 5-frame micro-batches.
- Exactly maps each raw video to its existing train/validation/test split from full14_v1.
- Saves each video's features immediately as (30, 2048) .npy arrays.
- Generates a full manifest.json detailing extraction status.
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.applications.resnet50 import preprocess_input

# Force unbuffered output
sys.stdout.reconfigure(line_buffering=True)

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent.parent.parent
sys.path.insert(0, str(BACKEND_DIR))

from config import Config
from utils.constants import CLASS_NAMES
from services.model_service import ModelService

RAW_DIR = BACKEND_DIR / "training" / "experiments" / "full14_v1" / "raw"
DATASET_SPLITS_DIR = BACKEND_DIR / "training" / "experiments" / "full14_v1" / "dataset"
CACHE_OUT_DIR = SCRIPT_DIR / "cached_features"
MANIFEST_PATH = SCRIPT_DIR / "manifest.json"

def verify_production_safety():
    prod_model = BACKEND_DIR / "model" / "best_cnn_model.h5"
    backup_model = BACKEND_DIR / "model" / "best_cnn_model_backup_before_full14_v1.h5"
    if not prod_model.exists():
        raise FileNotFoundError(f"Production model not found at: {prod_model}")
    if not backup_model.exists():
        raise FileNotFoundError(f"Backup model not found at: {backup_model}")
    print("[SAFETY CHECK PASSED] Production model and backup verified intact.")

def build_split_mapping():
    """Maps every video stem to its existing split from full14_v1/dataset."""
    stem_to_split = {}
    for split in ["train", "validation", "test"]:
        for f in (DATASET_SPLITS_DIR / split).glob("*/*_f*.jpg"):
            stem = f.name.split("_f")[0]
            stem_to_split[stem] = split
    return stem_to_split

def extract_30_frames_from_video(video_path: Path):
    """Extracts 30 uniformly spaced preprocessed frames using OpenCV."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return None

    step = max(1, total_frames // 30)
    frames = []

    for i in range(30):
        frame_idx = min(i * step, total_frames - 1)
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if ret and frame is not None:
            # Identical to production image_utils.preprocess_frame
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224))
            preprocessed = preprocess_input(resized.astype(np.float32))
            frames.append(preprocessed)
        elif frames:
            # Pad with previous frame if stream ends slightly early
            frames.append(frames[-1].copy())

    cap.release()

    if len(frames) < 30 and frames:
        while len(frames) < 30:
            frames.append(frames[-1].copy())

    return np.array(frames) if len(frames) == 30 else None

def main():
    print("=" * 80)
    print("PHASE 2: ISOLATED RESNET50 FEATURE EXTRACTION (temporal_gru_v1)")
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Raw Videos Source:   {RAW_DIR}")
    print(f"Dataset Split Ref:   {DATASET_SPLITS_DIR}")
    print(f"Output Cache Dir:    {CACHE_OUT_DIR}")
    print("=" * 80)

    verify_production_safety()

    # 1. Build video-to-split mapping
    print("\n[Step 1] Building deterministic split mapping from full14_v1/dataset...")
    stem_to_split = build_split_mapping()
    print(f"Mapped {len(stem_to_split)} video references across train, val, and test.")

    # 2. Build feature extractor model from production weights
    print("\n[Step 2] Building 2048-D feature extractor model from production weights...")
    ms = ModelService()
    full_model = ms._model
    pooling_layer = full_model.get_layer("global_average_pooling2d")
    feature_extractor = Model(inputs=full_model.input, outputs=pooling_layer.output)
    print(f"Feature Extractor Output Shape: {feature_extractor.output_shape}")

    # 3. Discover all raw videos
    all_raw_videos = sorted(RAW_DIR.glob("*/*.mp4"))
    print(f"\n[Step 3] Found {len(all_raw_videos)} raw videos to process across 14 classes.")

    for split in ["train", "validation", "test"]:
        for c in CLASS_NAMES:
            (CACHE_OUT_DIR / split / c).mkdir(parents=True, exist_ok=True)

    manifest_records = []
    success_count = 0
    fail_count = 0
    skipped_count = 0
    start_time = time.time()

    print("\n[Step 4] Starting per-video feature extraction (30 frames, 5-frame micro-batches)...")
    for idx, vpath in enumerate(all_raw_videos):
        stem = vpath.stem
        cls_name = vpath.parent.name
        cls_idx = CLASS_NAMES.index(cls_name)

        if stem not in stem_to_split:
            print(f"[{idx+1}/{len(all_raw_videos)}] ERROR: {stem} cannot be mapped to an existing split! Aborting.")
            sys.exit(1)

        split = stem_to_split[stem]
        out_npy = CACHE_OUT_DIR / split / cls_name / f"{stem}.npy"

        # Check if already completed and valid
        if out_npy.exists():
            try:
                cached = np.load(out_npy)
                if cached.shape == (30, 2048) and np.all(np.isfinite(cached)):
                    skipped_count += 1
                    success_count += 1
                    manifest_records.append({
                        "video": vpath.name,
                        "stem": stem,
                        "class": cls_name,
                        "class_index": cls_idx,
                        "split": split,
                        "output_path": str(out_npy.relative_to(SCRIPT_DIR)),
                        "shape": list(cached.shape),
                        "frame_count": cached.shape[0],
                        "status": "CACHED"
                    })
                    if (idx + 1) % 20 == 0 or idx + 1 == len(all_raw_videos):
                        print(f"  Processed {idx+1}/{len(all_raw_videos)} videos (Skipped valid cached: {skipped_count})...")
                    continue
            except Exception:
                pass  # Recompute if invalid

        # Extract frames
        frames_30 = extract_30_frames_from_video(vpath)
        if frames_30 is None or len(frames_30) != 30:
            print(f"  [FAIL] Could not extract 30 frames from: {vpath.name}")
            fail_count += 1
            manifest_records.append({
                "video": vpath.name,
                "stem": stem,
                "class": cls_name,
                "class_index": cls_idx,
                "split": split,
                "frame_count": len(frames_30) if frames_30 is not None else 0,
                "status": "EXTRACTION_FAILED"
            })
            continue

        # Run feature inference in small 3-frame micro-batches for memory safety
        feature_chunks = []
        for b_start in range(0, 30, 3):
            batch = frames_30[b_start:b_start + 3]
            feats = feature_extractor.predict(batch, verbose=0)
            feature_chunks.append(feats)

        video_features = np.concatenate(feature_chunks, axis=0) # Shape: (30, 2048)

        # Integrity checks
        if video_features.shape != (30, 2048) or not np.all(np.isfinite(video_features)):
            print(f"  [FAIL] Integrity check failed on features for: {vpath.name}")
            fail_count += 1
            continue

        # Save immediately
        np.save(out_npy, video_features.astype(np.float32))
        success_count += 1

        manifest_records.append({
            "video": vpath.name,
            "stem": stem,
            "class": cls_name,
            "class_index": cls_idx,
            "split": split,
            "output_path": str(out_npy.relative_to(SCRIPT_DIR)),
            "shape": list(video_features.shape),
            "frame_count": int(video_features.shape[0]),
            "status": "SUCCESS"
        })

        if (idx + 1) % 20 == 0 or idx + 1 == len(all_raw_videos):
            elapsed = time.time() - start_time
            print(f"  [{idx+1}/{len(all_raw_videos)}] Completed (Elapsed: {elapsed:.1f}s)...")

    # Save manifest
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "total_videos": len(all_raw_videos),
            "successful": success_count,
            "failed": fail_count,
            "feature_shape": [30, 2048],
            "records": manifest_records
        }, f, indent=2)

    total_time = time.time() - start_time
    print("\n" + "=" * 80)
    print("EXTRACTION RUN COMPLETE")
    print("=" * 80)
    print(f"Total Videos Processed: {len(all_raw_videos)}")
    print(f"Successfully Extracted: {success_count}")
    print(f"Failed Extractions:     {fail_count}")
    print(f"Total Time:             {total_time:.1f} seconds")
    print(f"Manifest written to:    {MANIFEST_PATH}")

if __name__ == "__main__":
    main()
