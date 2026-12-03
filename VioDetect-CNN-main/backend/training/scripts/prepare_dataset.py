import os
import sys
import argparse
import random
import shutil
from pathlib import Path
from typing import List
import cv2

# Add backend directory to sys.path
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

# Default output root (global dataset alongside the training scripts).
# Can be overridden per-experiment via --output / --destination.
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

def extract_uniform_frames(video_path: str, num_frames: int = 10, target_size=(224, 224)) -> List[cv2.Mat]:
    """Extracts num_frames uniformly spaced frames from a video file."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Warning: Could not open {video_path}")
        return []
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        return []
        
    interval = max(1, total_frames // num_frames)
    frames = []
    
    try:
        for i in range(num_frames):
            frame_idx = min(i * interval, total_frames - 1)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_resized = cv2.resize(frame, target_size)
            frames.append(frame_resized)
    finally:
        cap.release()
        
    return frames

def split_and_extract_videos(
    source_dir: Path,
    dataset_root: Path,
    frames_per_video: int = 10,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15
):
    """
    Ingests videos from source_dir, performs video-level deterministic splitting
    (to strictly prevent data leakage), and extracts frames to train, validation,
    and test folders under dataset_root.

    Class discovery is SOURCE-DRIVEN: only subdirectories that exist inside
    source_dir are processed.  This means the function works correctly for both
    the full 14-class global dataset and any focused subset (e.g. focused_v1
    with 5 classes) without needing to modify constants.py.
    """
    random.seed(seed)
    print("=" * 80)
    print("DATASET PREPARATION & FRAME SAMPLING PIPELINE")
    print(f"Source Directory:     {source_dir}")
    print(f"Target Dataset Root:  {dataset_root}")
    print(f"Frames Per Video:     {frames_per_video}")
    print(f"Split Ratios:         Train: {train_ratio*100:.0f}%, Val: {val_ratio*100:.0f}%, Test: {test_ratio*100:.0f}%")
    print(f"Random Seed:          {seed} (deterministic)")
    print("=" * 80)

    video_exts = {'.mp4', '.avi', '.mkv', '.mov', '.wmv'}

    # Discover classes from the source directory itself, not from the global
    # 14-class list.  This keeps the script self-contained and experiment-agnostic.
    class_dirs = sorted(d for d in source_dir.iterdir() if d.is_dir())
    if not class_dirs:
        print(f"ERROR: No class subdirectories found in source: {source_dir}")
        sys.exit(1)

    print(f"Classes found in source: {[d.name for d in class_dirs]}")

    for class_dir in class_dirs:
        class_name = class_dir.name
        class_src = class_dir

        videos = [f for f in class_src.iterdir() if f.is_file() and f.suffix.lower() in video_exts]
        if not videos:
            print(f"No video files found for class: {class_name}  (skipping)")
            continue

        random.shuffle(videos)
        n_total = len(videos)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)

        splits = {
            "train":      videos[:n_train],
            "validation": videos[n_train:n_train + n_val],
            "test":       videos[n_train + n_val:]
        }

        print(
            f"\nProcessing {class_name}: {n_total} videos "
            f"(Train: {len(splits['train'])}, "
            f"Val: {len(splits['validation'])}, "
            f"Test: {len(splits['test'])})"
        )

        for split_name, split_videos in splits.items():
            dest_dir = dataset_root / split_name / class_name
            dest_dir.mkdir(parents=True, exist_ok=True)

            for v in split_videos:
                frames = extract_uniform_frames(str(v), num_frames=frames_per_video)
                base_stem = v.stem
                for idx, frame in enumerate(frames):
                    out_path = dest_dir / f"{base_stem}_f{idx:03d}.jpg"
                    cv2.imwrite(str(out_path), frame)

    print("\nDataset preparation completed successfully without data leakage.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=(
            "Prepare a video dataset with uniform frame sampling and "
            "video-level split protection (no data leakage).\n"
            "Works for both the full 14-class global dataset and any "
            "focused experiment subset."
        )
    )
    parser.add_argument(
        "--source", type=str, required=True,
        help="Path to raw source directory containing class subfolders of videos."
    )
    parser.add_argument(
        "--output", "--destination", dest="output", type=str, default=None,
        help=(
            "Path where train/validation/test frame folders will be written. "
            f"Defaults to {DEFAULT_DATASET_ROOT} when omitted. "
            "For focused_v1 pass: "
            "backend/training/experiments/focused_v1/dataset"
        )
    )
    parser.add_argument(
        "--frames-per-video", type=int, default=10,
        help="Number of uniformly spaced frames to extract per video (default: 10)."
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Fixed random seed for reproducible video-level splits (default: 42)."
    )
    args = parser.parse_args()

    dataset_root = Path(args.output) if args.output else DEFAULT_DATASET_ROOT

    split_and_extract_videos(
        Path(args.source),
        dataset_root=dataset_root,
        frames_per_video=args.frames_per_video,
        seed=args.seed,
    )
