import os
import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List, Any
import numpy as np
from PIL import Image

# Add backend directory to sys.path to access utils and config
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

# Default dataset root (global 14-class dataset).
# Can be overridden per-experiment via --dataset.
DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset"
DEFAULT_RESULTS_DIR  = Path(__file__).resolve().parent.parent / "results"

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mkv', '.mov'}


def discover_classes(dataset_root: Path) -> List[str]:
    """
    Discover class names from what is actually present in the dataset directory.

    Checks all three split subdirs (train, validation, test) and returns the
    union of class-folder names found in any of them, sorted alphabetically.
    This makes the inspector work correctly for both the full 14-class global
    dataset and any focused experiment subset (e.g. 5-class focused_v1).
    """
    found: set = set()
    for split in ("train", "validation", "test"):
        split_dir = dataset_root / split
        if split_dir.is_dir():
            found.update(d.name for d in split_dir.iterdir() if d.is_dir())
    return sorted(found)


def resolve_results_dir(dataset_root: Path) -> Path:
    """
    Determine where to write the JSON report.

    Rule: if the dataset path is inside an 'experiments' subdirectory, write
    the report into a sibling 'results/' folder next to 'dataset/'.  This
    keeps experiment results isolated from the global results directory and
    prevents overwriting the global report.

    Example:
      dataset_root = .../experiments/focused_v1/dataset
      results_dir  = .../experiments/focused_v1/results

    Otherwise fall back to the standard global results directory.
    """
    parts = dataset_root.parts
    if "experiments" in parts:
        # Go up to the experiment root (parent of 'dataset')
        return dataset_root.parent / "results"
    return DEFAULT_RESULTS_DIR


def inspect_split_class(class_dir: Path) -> Dict[str, Any]:
    """Inspect all image/video files within a class directory for integrity and size."""
    if not class_dir.exists():
        return {"total": 0, "valid": 0, "corrupted": 0}

    total = 0
    valid = 0
    corrupted = 0

    for f in class_dir.iterdir():
        if f.is_file():
            ext = f.suffix.lower()
            if ext in IMAGE_EXTENSIONS:
                total += 1
                try:
                    with Image.open(f) as img:
                        img.verify()
                    valid += 1
                except Exception:
                    corrupted += 1
            elif ext in VIDEO_EXTENSIONS:
                total += 1
                if f.stat().st_size > 1024:
                    valid += 1
                else:
                    corrupted += 1

    return {
        "total": total,
        "valid": valid,
        "corrupted": corrupted,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Dataset quality and integrity inspection report. "
            "Works for both the full 14-class global dataset and any focused "
            "experiment subset. Classes are discovered from the dataset directory "
            "itself -- no need to list them explicitly."
        )
    )
    parser.add_argument(
        "--dataset", type=str, default=None,
        help=(
            "Path to the dataset root containing train/, validation/, and test/ "
            f"subfolders. Defaults to {DEFAULT_DATASET_ROOT} when omitted. "
            "Example for focused_v1: "
            "backend/training/experiments/focused_v1/dataset"
        ),
    )
    args = parser.parse_args()

    dataset_root = Path(args.dataset) if args.dataset else DEFAULT_DATASET_ROOT
    results_dir  = resolve_results_dir(dataset_root)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Discover classes present in this dataset (source-driven, not constants-driven)
    class_names = discover_classes(dataset_root)
    n_classes   = len(class_names)

    if n_classes == 0:
        print(f"ERROR: No class folders found in {dataset_root}")
        print("  Make sure train/, validation/, and test/ subdirs exist and contain class folders.")
        sys.exit(1)

    print("=" * 80)
    print(f"{n_classes}-CLASS DATASET QUALITY & INTEGRITY INSPECTION REPORT")
    print("=" * 80)
    print(f"Inspecting directory: {dataset_root}")
    print(f"Classes discovered  : {class_names}")

    splits = ["train", "validation", "test"]
    stats: Dict[str, Dict[str, Dict[str, Any]]] = {s: {} for s in splits}
    totals_per_class: Dict[str, int] = {c: 0 for c in class_names}

    for split in splits:
        split_dir = dataset_root / split
        for c in class_names:
            class_dir = split_dir / c
            res = inspect_split_class(class_dir)
            stats[split][c] = res
            totals_per_class[c] += res["valid"]

    # Table
    print("\n{:<16} | {:<8} | {:<12} | {:<8} | {:<8} | {:<10}".format(
        "Class Name", "Train", "Validation", "Test", "Total", "Status"
    ))
    print("-" * 75)

    missing_classes: List[str]   = []
    available_classes: List[str] = []

    for c in class_names:
        tr  = stats["train"][c]["valid"]
        val = stats["validation"][c]["valid"]
        te  = stats["test"][c]["valid"]
        tot = totals_per_class[c]

        status = "AVAILABLE" if tot > 0 else "MISSING"
        if tot == 0:
            missing_classes.append(c)
        else:
            available_classes.append(c)

        print("{:<16} | {:<8} | {:<12} | {:<8} | {:<8} | {:<10}".format(
            c, tr, val, te, tot, status
        ))

    print("-" * 75)
    total_train = sum(stats["train"][c]["valid"] for c in class_names)
    total_val   = sum(stats["validation"][c]["valid"] for c in class_names)
    total_test  = sum(stats["test"][c]["valid"] for c in class_names)
    grand_total = sum(totals_per_class.values())

    print("{:<16} | {:<8} | {:<12} | {:<8} | {:<8}".format(
        "TOTAL", total_train, total_val, total_test, grand_total
    ))
    print("=" * 80)

    # Class weights (useful for training balancing)
    class_weights: Dict[int, float] = {}
    if total_train > 0:
        for i, c in enumerate(class_names):
            cnt = stats["train"][c]["valid"]
            class_weights[i] = round(total_train / (n_classes * cnt), 4) if cnt > 0 else 1.0

    print(f"\nClasses with data : {len(available_classes)} / {n_classes}")
    print(f"Missing classes   : {len(missing_classes)} / {n_classes}")
    if missing_classes:
        print(f"Missing list: {missing_classes}")

    # JSON report
    report = {
        "dataset_root":            str(dataset_root),
        "class_names":             class_names,
        "n_classes":               n_classes,
        "splits":                  stats,
        "totals_per_class":        totals_per_class,
        "grand_total":             grand_total,
        "total_train":             total_train,
        "total_val":               total_val,
        "total_test":              total_test,
        "missing_classes":         missing_classes,
        "available_classes":       available_classes,
        "computed_class_weights":  class_weights,
        "is_dataset_complete":     len(missing_classes) == 0 and grand_total > 0,
    }

    output_path = results_dir / "dataset_quality_report.json"
    with open(output_path, "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\nReport written to: {output_path}")


if __name__ == "__main__":
    main()
