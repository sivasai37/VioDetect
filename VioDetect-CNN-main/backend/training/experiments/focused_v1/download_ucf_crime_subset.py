"""
download_ucf_crime_subset.py
============================
UCF-Crime Focused-5 Subset Download Helper
Experiment: focused_v1

PURPOSE
-------
Downloads 20 training videos per class (100 total) of the official UCF-Crime
dataset from Hugging Face (mteb/ucf-crime) as INDIVIDUAL MP4 FILES.
No large ZIP archives are ever downloaded.

TRAIN / TEST LEAKAGE PREVENTION  -- KEY CHANGE FROM ORIGINAL
-------------------------------------------------------------
The old script blindly selected the first 20 videos numerically
(Explosion001..Explosion020), which could include official TEST-split videos.

This version enforces the official UCF-Crime Action Recognition train split:

  For anomaly classes (Explosion, Fighting, RoadAccidents, Shooting):
    - Downloads 4 official split files from the HF repo:
        UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_001.txt
        UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_002.txt
        UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_003.txt
        UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_004.txt
    - Selects ONLY videos whose filename stem appears in those train split files.
    - Videos in the official TEST split are NEVER downloaded.

  For NormalVideos:
    - Sources ONLY from videos/Training_Normal/ in the HF repo.
    - videos/Testing_Normal/ is COMPLETELY EXCLUDED.
    - The existing Media2.mp4 is protected and does NOT count toward the 20.

SAFETY GUARANTEES
-----------------
  - NEVER modifies production code or best_cnn_model.h5
  - NEVER starts training
  - Dry-run shows the exact plan before any MP4 is downloaded
  - Requires explicit "yes" confirmation before any download starts
  - Skips files that already exist (safe to re-run)
  - Places files ONLY inside:
      backend/training/experiments/focused_v1/raw/<ClassName>/
  - Uses D:/huggingface_cache for the HF cache (not C: drive)

OFFICIAL SOURCE
---------------
  UCF-Crime Dataset (CVPR 2018) by Sultani, Chen and Shah
  Hugging Face: https://huggingface.co/datasets/mteb/ucf-crime

HOW TO USE
----------
  Prerequisites:
      pip install "huggingface_hub>=0.20.0"

  Step 1 - Dry run (NO MP4 downloads -- split TXT metadata only):
      python download_ucf_crime_subset.py --dry-run

  Step 2 - Actual download (after reviewing dry-run output):
      python download_ucf_crime_subset.py --download

  Step 3 - After download completes, run frame extraction:
      cd d:\\kiran\\VioDetect-CNN-main\\VioDetect-CNN-main
      python backend/training/scripts/prepare_dataset.py ^
          --source backend/training/experiments/focused_v1/raw ^
          --frames-per-video 10

CLASS MAPPING (preserves original 14-class model indices)
----------------------------------------------------------
  Explosion     -> index 5   (HF: videos/Explosion/)
  Fighting      -> index 6   (HF: videos/Fighting/)
  NormalVideos  -> index 7   (HF: videos/Training_Normal/)   -- NOT Testing_Normal
  RoadAccidents -> index 8   (HF: videos/RoadAccidents/)
  Shooting      -> index 10  (HF: videos/Shooting/)
"""

import os
import sys
import argparse
import shutil
from pathlib import Path
from typing import Dict, List, Set, Tuple

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

# Experiment root -- all output goes here
SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "raw"

VIDEOS_PER_CLASS = 20

# Hugging Face dataset -- individual file downloads, no ZIPs
HF_DATASET_REPO = "mteb/ucf-crime"
HF_REPO_TYPE = "dataset"

# Separate HF repo that hosts the official UCF-Crime Action Recognition split
# files.  mteb/ucf-crime does NOT contain these split TXT files, but
# jinmang2/ucf_crime does (verified 2026-09-12).
HF_SPLIT_REPO = "jinmang2/ucf_crime"

# Cache on D: drive to protect the OS drive from multi-GB cache growth
HF_CACHE_DIR = Path("D:/huggingface_cache/ucf-crime")

# Official UCF-Crime Action Recognition split files (within the HF repository).
# These are small text files (<100 KB each) that define the official train/test
# partition used in the CVPR 2018 paper.  Fetched even during --dry-run so
# that split membership can be verified without downloading any MP4 files.
TRAIN_SPLIT_FILES = [
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_001.txt",
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_002.txt",
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_003.txt",
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_004.txt",
]

# The 5 target classes for focused_v1.
# use_train_split = True  -> video stem MUST appear in the official TRAIN split
# use_train_split = False -> the entire HF folder IS the training partition
CLASSES: Dict[str, dict] = {
    "Explosion": {
        "dest_folder": "Explosion",
        "hf_folder": "videos/Explosion",
        "ucf_prefix": "Explosion",
        "use_train_split": True,
    },
    "Fighting": {
        "dest_folder": "Fighting",
        "hf_folder": "videos/Fighting",
        "ucf_prefix": "Fighting",
        "use_train_split": True,
    },
    "NormalVideos": {
        "dest_folder": "NormalVideos",
        # Explicitly Training_Normal -- Testing_Normal is never touched
        "hf_folder": "videos/Training_Normal",
        "ucf_prefix": "Normal_Videos",
        "use_train_split": False,
    },
    "RoadAccidents": {
        "dest_folder": "RoadAccidents",
        "hf_folder": "videos/RoadAccidents",
        "ucf_prefix": "RoadAccidents",
        "use_train_split": True,
    },
    "Shooting": {
        "dest_folder": "Shooting",
        "hf_folder": "videos/Shooting",
        "ucf_prefix": "Shooting",
        "use_train_split": True,
    },
}

# Files already present locally that must never be deleted, overwritten,
# or counted toward the 20 UCF downloads per class.
PROTECTED_LOCAL_FILES: Set[str] = {"Media2.mp4"}


# ---------------------------------------------------------------------------
# DEPENDENCY CHECK
# ---------------------------------------------------------------------------

def check_hf_available() -> bool:
    """Return True if huggingface_hub is importable."""
    try:
        import huggingface_hub  # noqa: F401
        return True
    except ImportError:
        return False


def require_hf() -> None:
    """Exit with a clear install message if huggingface_hub is missing."""
    if not check_hf_available():
        print("\nERROR: huggingface_hub is not installed.")
        print("  Install with:  pip install huggingface_hub>=0.20.0")
        print("  Then re-run this script.")
        sys.exit(1)


# ---------------------------------------------------------------------------
# BANNER & FOLDER STATE  (preserved from original)
# ---------------------------------------------------------------------------

def print_banner() -> None:
    print("\n" + "=" * 72)
    print("  UCF-Crime Focused-5 Subset Download Helper")
    print("  Experiment : focused_v1")
    print("  Source     : Hugging Face (mteb/ucf-crime) -- individual MP4 files")
    print("  Split      : Official UCF-Crime Action Recognition train splits")
    print("=" * 72)


def check_existing_files() -> None:
    """Print the current state of all raw class folders (preserved logic)."""
    print("\n--- CURRENT STATE OF RAW FOLDERS ---\n")
    for class_name, cfg in CLASSES.items():
        dest = RAW_DIR / cfg["dest_folder"]
        dest.mkdir(parents=True, exist_ok=True)

        # Count UCF videos already present (exclude protected local files)
        ucf_videos = [
            f for f in dest.iterdir()
            if f.is_file()
            and f.suffix.lower() in {".mp4", ".avi", ".mkv", ".mov"}
            and f.name not in PROTECTED_LOCAL_FILES
        ]
        protected = [f for f in dest.iterdir() if f.name in PROTECTED_LOCAL_FILES]

        ucf_count = len(ucf_videos)
        if ucf_count >= VIDEOS_PER_CLASS:
            status = f"OK ({ucf_count} UCF videos)"
        else:
            status = f"{ucf_count}/{VIDEOS_PER_CLASS} UCF videos"

        if protected:
            prot_names = ", ".join(p.name for p in protected)
            status += f"  | protected (not counted): {prot_names}"

        print(f"  {class_name:16s}: {status}")
    print()


# ---------------------------------------------------------------------------
# SPLIT FILE FETCHING & PARSING
# ---------------------------------------------------------------------------

def fetch_train_split_stems() -> Set[str]:
    """
    Fetch the 4 official UCF-Crime Action Recognition train split TXT files
    from jinmang2/ucf_crime on Hugging Face and return the union of video
    stems they contain.

    These TXT files are tiny (<100 KB each) and are cached to HF_CACHE_DIR.
    They are fetched even during --dry-run because they are METADATA, not
    training data.  No MP4 video files are downloaded by this function.

    NOTE: The split files live in a DIFFERENT HF repo from the videos:
      Split files : jinmang2/ucf_crime   (HF_SPLIT_REPO)
      Video files : mteb/ucf-crime       (HF_DATASET_REPO)

    Returns:
        Set of video stem strings, e.g. {"Explosion001_x264", "Fighting003_x264"}

    Exits:
        sys.exit(1) if ALL four split files fail to fetch.  No fallback.
    """
    from huggingface_hub import hf_hub_download

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_stems: Set[str] = set()

    print("\n--- FETCHING OFFICIAL UCF-CRIME TRAIN SPLIT FILES ---\n")
    print(f"  Source repo: {HF_SPLIT_REPO}")
    print("  (Small text files -- no video data downloaded)\n")

    any_ok = False
    for split_path in TRAIN_SPLIT_FILES:
        short = split_path.split("/")[-1]
        try:
            local = hf_hub_download(
                repo_id=HF_SPLIT_REPO,       # <-- jinmang2/ucf_crime, NOT mteb/ucf-crime
                filename=split_path,
                repo_type=HF_REPO_TYPE,
                cache_dir=str(HF_CACHE_DIR),
            )
            stems = _parse_split_txt(Path(local))
            print(f"  [OK]   {short:20s}: {len(stems):4d} entries")
            all_stems.update(stems)
            any_ok = True
        except Exception as exc:
            print(f"  [FAIL] {short:20s}: {exc}")

    if not any_ok:
        print("\n" + "!" * 72)
        print("  FATAL: Could not fetch ANY official train split files.")
        print(f"  Repo tried: {HF_SPLIT_REPO}")
        print("  Path tried: UCF_Crimes-Train-Test-Split/Action_Recognition_splits/")
        print()
        print("  NO FALLBACK will be used. Fallback pattern selection was")
        print("  intentionally removed to prevent train/test data leakage.")
        print()
        print("  To fix:")
        print("    1. Check your internet connection.")
        print("    2. Run: python -c \"from huggingface_hub import hf_hub_download; "
              "print(hf_hub_download('jinmang2/ucf_crime', "
              "'UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_001.txt', "
              "repo_type='dataset'))\"")
        print("    3. If the repo is gated, accept the terms at:")
        print("       https://huggingface.co/datasets/jinmang2/ucf_crime")
        print("!" * 72)
        sys.exit(1)

    print(f"\n  Total unique training stems across all splits: {len(all_stems)}")
    return all_stems


def _parse_split_txt(path: Path) -> Set[str]:
    """
    Parse a UCF-Crime split text file into a set of video stems (no extension).

    Handles all common line formats:
      - "Explosion001_x264 1"           (stem + label)
      - "Explosion/Explosion001_x264 1" (path/stem + label)
      - "Explosion001_x264.mp4"         (stem with extension)
      - "Explosion001_x264"             (bare stem)
    """
    stems: Set[str] = set()
    video_exts = {".mp4", ".avi", ".mkv", ".mov"}
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                # Take the first whitespace-separated token
                token = line.split()[0]
                # Drop any leading directory component (e.g. "Explosion/")
                token = token.split("/")[-1]
                # Strip any video extension
                for ext in video_exts:
                    if token.lower().endswith(ext):
                        token = token[: -len(ext)]
                        break
                if token:
                    stems.add(token)
    except Exception as exc:
        print(f"    [WARN] Could not parse {path.name}: {exc}")
    return stems


# ---------------------------------------------------------------------------
# HF FILE LISTING  (used for NormalVideos, which has no split file)
# ---------------------------------------------------------------------------

def list_hf_class_videos(class_name: str, cfg: dict) -> List[str]:
    """
    List all video file paths available under cfg["hf_folder"] in the HF repo.
    Returns HF-relative paths sorted alphabetically for deterministic selection.
    This is a metadata call only -- no files are downloaded.
    """
    from huggingface_hub import list_repo_files

    prefix = cfg["hf_folder"] + "/"
    print(f"  Listing HF metadata for {class_name} ({prefix})...", end=" ", flush=True)
    try:
        files = sorted(
            f for f in list_repo_files(
                repo_id=HF_DATASET_REPO,
                repo_type=HF_REPO_TYPE,
            )
            if f.startswith(prefix) and Path(f).suffix.lower() in {".mp4", ".avi", ".mkv"}
        )
        print(f"{len(files)} video(s) available.")
        return files
    except Exception as exc:
        print(f"\n  [ERROR] listing HF files for {class_name}: {exc}")
        return []


# ---------------------------------------------------------------------------
# DOWNLOAD PLAN BUILDER
# ---------------------------------------------------------------------------

# Plan type: class_name -> list of (hf_path, filename, is_split_verified)
#   hf_path          : repo-relative path  e.g. "videos/Explosion/Explosion001_x264.mp4"
#   filename         : bare filename        e.g. "Explosion001_x264.mp4"
#   is_split_verified: True if confirmed in official train split TXT
Plan = Dict[str, List[Tuple[str, str, bool]]]


def build_download_plan(train_stems: Set[str]) -> Plan:
    """
    Build the complete download plan for all 5 classes.

    Anomaly classes (use_train_split = True):
      - Derives candidate filenames directly from train_stems, filtered by
        the class ucf_prefix.  No HF file listing call is needed.
      - Only videos confirmed in the official TRAIN split are selected.
      - Takes the first VIDEOS_PER_CLASS entries in sorted order.
      - If train_stems is empty the function will never be reached because
        fetch_train_split_stems() already called sys.exit(1).

    NormalVideos (use_train_split = False):
      - Calls list_hf_class_videos() to get actual filenames from
        videos/Training_Normal/ in the HF repo (metadata only, no download).
      - Skips any filename present in PROTECTED_LOCAL_FILES.
      - is_split_verified = True by convention: Training_Normal IS the
        official training partition for normal videos in UCF-Crime.

    Returns: { class_name: [(hf_path, filename, is_split_verified), ...] }
    """
    # Defensive guard: build_download_plan must never run without verified stems.
    if not train_stems:
        print("\nFATAL: build_download_plan called with empty train_stems.")
        print("  fetch_train_split_stems() should have already exited. Stopping.")
        sys.exit(1)

    print("\n--- BUILDING DOWNLOAD PLAN ---\n")
    plan: Plan = {}

    for class_name, cfg in CLASSES.items():
        dest_dir = RAW_DIR / cfg["dest_folder"]
        dest_dir.mkdir(parents=True, exist_ok=True)

        if cfg["use_train_split"]:
            # ----------------------------------------------------------------
            # ANOMALY CLASS: select videos from official train split stems only.
            # There is NO fallback. If stems are empty the guard above exits.
            # ----------------------------------------------------------------
            prefix = cfg["ucf_prefix"]
            class_stems = sorted(s for s in train_stems if s.startswith(prefix))

            if len(class_stems) < VIDEOS_PER_CLASS:
                print(
                    f"  ERROR: Only {len(class_stems)} training stems found for {class_name}"
                    f" in the official split (need {VIDEOS_PER_CLASS})."
                )
                print("  Cannot continue without the required number of split-verified videos.")
                sys.exit(1)

            selected_stems = class_stems[:VIDEOS_PER_CLASS]
            entries: List[Tuple[str, str, bool]] = [
                (
                    f"{cfg['hf_folder']}/{stem}.mp4",
                    f"{stem}.mp4",
                    True,   # confirmed in official TRAIN split
                )
                for stem in selected_stems
            ]
            extra = len(class_stems) - len(selected_stems)
            note = f" ({extra} more training videos available but not needed)" if extra else ""
            print(
                f"  {class_name}: {len(class_stems)} training stems in official split"
                f" -> selecting first {len(selected_stems)}{note}"
            )

        else:
            # ----------------------------------------------------------------
            # NORMAL VIDEOS: list actual files from Training_Normal HF folder
            # ----------------------------------------------------------------
            hf_files = list_hf_class_videos(class_name, cfg)
            entries = []
            for hf_path in hf_files:
                filename = Path(hf_path).name
                if filename in PROTECTED_LOCAL_FILES:
                    print(f"    Skipping protected local file: {filename}")
                    continue
                entries.append((hf_path, filename, True))  # Training_Normal = train
                if len(entries) >= VIDEOS_PER_CLASS:
                    break

            if len(entries) < VIDEOS_PER_CLASS:
                print(
                    f"  WARNING: Only {len(entries)} NormalVideos available in HF repo"
                    f" (target was {VIDEOS_PER_CLASS})."
                )

        plan[class_name] = entries

    return plan


# ---------------------------------------------------------------------------
# DRY-RUN REPORT
# ---------------------------------------------------------------------------

def print_dry_run_report(plan: Plan) -> None:
    """Print the complete per-class download plan. No MP4 files are downloaded."""
    print("\n" + "=" * 72)
    print("  DRY-RUN REPORT -- no MP4 video files will be downloaded")
    print("  Showing the exact videos that WOULD be downloaded on --download")
    print("=" * 72)

    grand_total = 0
    total_to_download = 0
    any_fallback = False

    for class_name, entries in plan.items():
        cfg = CLASSES[class_name]
        dest_dir = RAW_DIR / cfg["dest_folder"]

        already_ucf = {
            f.name for f in dest_dir.iterdir()
            if f.is_file()
            and f.suffix.lower() in {".mp4", ".avi", ".mkv"}
            and f.name not in PROTECTED_LOCAL_FILES
        }
        protected_present = [
            f.name for f in dest_dir.iterdir() if f.name in PROTECTED_LOCAL_FILES
        ]

        split_source = (
            "Official UCF-Crime train_001..train_004.txt"
            if cfg["use_train_split"]
            else "videos/Training_Normal/ (official training partition, not Testing_Normal)"
        )

        print(f"\n  +-- CLASS: {class_name}")
        print(f"  |   HF folder    : {cfg['hf_folder']}/")
        print(f"  |   Split source : {split_source}")
        print(f"  |   Destination  : {dest_dir}")
        print(f"  |   UCF present  : {len(already_ucf)} video(s) already here (will be skipped)")
        if protected_present:
            print(f"  |   Protected    : {', '.join(protected_present)} (never counted/deleted)")
        print(f"  |")
        print(f"  |   {'#':>3}  {'Filename':<38} {'Split Status':>14}  Action")
        print(f"  |   {'---':>3}  {'-'*38} {'-'*14}  ------")

        need_dl = 0
        for idx, (hf_path, filename, is_verified) in enumerate(entries, 1):
            action = "SKIP (exists)" if filename in already_ucf else "DOWNLOAD"
            if action == "DOWNLOAD":
                need_dl += 1
            split_tag = "TRAIN ok" if is_verified else "FALLBACK !"
            if not is_verified:
                any_fallback = True
            print(f"  |   {idx:>3}  {filename:<38} {split_tag:>14}  {action}")

        print(f"  |")
        print(f"  +-- Selected: {len(entries)}  |  Already present: {len(already_ucf)}  |  To download: {need_dl}")

        grand_total += len(entries)
        total_to_download += need_dl

    lo_gb = max(1, total_to_download * 50 // 1024)
    hi_gb = max(1, total_to_download * 200 // 1024)

    print("\n" + "=" * 72)
    print(f"  TOTAL SELECTED   : {grand_total} videos across {len(plan)} classes")
    print(f"  ALREADY PRESENT  : {grand_total - total_to_download} (will be skipped)")
    print(f"  TO DOWNLOAD      : {total_to_download}")
    print(f"  TARGET           : {VIDEOS_PER_CLASS * len(CLASSES)} videos (100 total)")
    print()
    print(f"  Estimated size   : ~50-200 MB per video (UCF-Crime surveillance clips)")
    print(f"  Rough total est. : ~{lo_gb}-{hi_gb} GB for {total_to_download} new downloads")
    print()

    if any_fallback:
        print("  ! WARNING: Some entries are marked FALLBACK.")
        print("    Split files could not be fetched -- train/test leakage is unverified.")
        print("    Fix your HF connection then re-run --dry-run to verify.")
    else:
        print("  OK: ALL anomaly-class videos are verified against the official")
        print("      UCF-Crime TRAIN split. No test-split video enters your dataset.")

    normal_cfg = CLASSES["NormalVideos"]
    print(f"\n  OK: NormalVideos sourced ONLY from: {normal_cfg['hf_folder']}/")
    print("      videos/Testing_Normal/ is completely excluded.")

    norm_dir = RAW_DIR / "NormalVideos"
    if (norm_dir / "Media2.mp4").exists():
        print("\n  OK: Media2.mp4 is present and PROTECTED.")
        print("      It will NOT be counted as one of the 20 UCF NormalVideos.")
        print("      It will NOT be deleted, moved, or overwritten.")

    print("=" * 72)


# ---------------------------------------------------------------------------
# ACTUAL DOWNLOAD
# ---------------------------------------------------------------------------

def download_videos(plan: Plan) -> None:
    """
    Download planned MP4 files from HF individually.
    Each file is fetched to HF_CACHE_DIR then copied to the raw/ destination.
    Skips any file already present -- fully safe to re-run after partial failure.
    """
    from huggingface_hub import hf_hub_download

    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    grand_total = sum(len(v) for v in plan.values())
    downloaded = skipped = failed = global_idx = 0

    print("\n" + "=" * 72)
    print("  STARTING INDIVIDUAL FILE DOWNLOAD")
    print(f"  Repo  : https://huggingface.co/datasets/{HF_DATASET_REPO}")
    print(f"  Cache : {HF_CACHE_DIR}")
    print(f"  Total : {grand_total} files targeted")
    print("=" * 72)

    for class_name, entries in plan.items():
        cfg = CLASSES[class_name]
        dest_dir = RAW_DIR / cfg["dest_folder"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        existing_names = {f.name for f in dest_dir.iterdir() if f.is_file()}

        print(f"\n  [{class_name}] -- {len(entries)} targeted")
        print(f"  Destination: {dest_dir}\n")

        for hf_path, filename, is_verified in entries:
            global_idx += 1
            dest_file = dest_dir / filename
            progress = f"[{global_idx:3d}/{grand_total}]"

            if filename in existing_names:
                print(f"  {progress} {filename}  -> SKIPPED (already exists)")
                skipped += 1
                continue

            print(f"  {progress} {filename}  -> downloading...", end=" ", flush=True)
            try:
                cached = hf_hub_download(
                    repo_id=HF_DATASET_REPO,
                    filename=hf_path,
                    repo_type=HF_REPO_TYPE,
                    cache_dir=str(HF_CACHE_DIR),
                )
                shutil.copy2(cached, dest_file)
                size_mb = dest_file.stat().st_size / (1024 * 1024)
                print(f"OK ({size_mb:.1f} MB)")
                downloaded += 1
            except Exception as exc:
                print(f"FAILED: {exc}")
                failed += 1

    print("\n" + "=" * 72)
    print("  DOWNLOAD SUMMARY")
    print(f"  Downloaded : {downloaded}")
    print(f"  Skipped    : {skipped}  (already existed)")
    print(f"  Failed     : {failed}")
    print("=" * 72)

    if failed > 0:
        print(
            f"\n  {failed} file(s) failed. Re-run --download to retry --\n"
            "  the script automatically skips already-completed files."
        )


# ---------------------------------------------------------------------------
# NEXT STEPS  (preserved + updated for HF workflow)
# ---------------------------------------------------------------------------

def print_next_steps() -> None:
    print("\n" + "=" * 72)
    print("  WHAT TO DO NEXT  (after all 100 videos are in raw/)")
    print("=" * 72)
    print(f"""
1. Verify raw folders show {VIDEOS_PER_CLASS} UCF videos per class:
     python download_ucf_crime_subset.py --dry-run

2. Run frame extraction (70/15/15 video-level split, 10 frames per video):
     cd d:\\kiran\\VioDetect-CNN-main\\VioDetect-CNN-main
     python backend/training/scripts/prepare_dataset.py ^
         --source backend/training/experiments/focused_v1/raw ^
         --frames-per-video 10

3. Verify dataset quality and integrity:
     python backend/training/scripts/inspect_dataset.py

4. ONLY THEN consider fine-tuning (a separate, explicit decision).
""")


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    print_banner()

    parser = argparse.ArgumentParser(
        description=(
            "UCF-Crime Focused-5 Subset Download Helper.\n"
            "Downloads individual MP4s from Hugging Face (mteb/ucf-crime).\n"
            "Enforces the official UCF-Crime train split to prevent data leakage."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Show the full download plan without downloading any MP4 files. "
            "The official train split TXT files (<500 KB total) are fetched to "
            "verify split membership -- no video files are downloaded."
        ),
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help=(
            "Download the selected 100 UCF-Crime training videos from HF. "
            "Shows a dry-run report first and requires explicit yes confirmation."
        ),
    )
    args = parser.parse_args()

    require_hf()
    check_existing_files()

    # Fetch and parse official train split TXT files from jinmang2/ucf_crime.
    # Runs in BOTH --dry-run and --download modes.
    # Hard-exits via sys.exit(1) if all four split files fail -- no fallback.
    train_stems = fetch_train_split_stems()

    # train_stems is guaranteed non-empty here (fetch_train_split_stems exits on failure).
    # build_download_plan also has a defensive guard against empty stems.
    plan = build_download_plan(train_stems)

    if args.dry_run:
        print_dry_run_report(plan)
        print("\n[DRY RUN COMPLETE] No MP4 files were downloaded.")
        print_next_steps()
        return

    if args.download:
        print_dry_run_report(plan)
        print("\n" + "!" * 72)
        print("  You are about to download up to 100 UCF-Crime MP4 video files.")
        print("  Estimated download size: 5-40 GB (depends on video lengths).")
        print(f"  HF cache will be written to: {HF_CACHE_DIR}")
        print("!" * 72)
        confirm = input("\n  Type yes to confirm and start downloading: ").strip().lower()
        if confirm != "yes":
            print("\n  Download cancelled. Nothing was downloaded.")
            return
        download_videos(plan)
        print_next_steps()
        return

    # No flag provided -- show state and instructions
    print("\n[NO ACTION TAKEN]")
    print("  Run with --dry-run   to see the full download plan (safe).")
    print("  Run with --download  to download the 100 training videos.")
    print_next_steps()


if __name__ == "__main__":
    main()
