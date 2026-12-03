"""
download_full14.py
============================
UCF-Crime Full 14-Class Download Helper
Experiment: full14_v1

PURPOSE
-------
Downloads 20 training videos per class (280 total) of the official UCF-Crime
dataset from Hugging Face (mteb/ucf-crime).
Reuses already downloaded files from the focused_v1 experiment.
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

SCRIPT_DIR = Path(__file__).resolve().parent
RAW_DIR = SCRIPT_DIR / "raw"
BASE_BACKEND = SCRIPT_DIR.parent.parent.parent
FOCUSED_RAW_DIR = SCRIPT_DIR.parent / "focused_v1" / "raw"

VIDEOS_PER_CLASS = 20

HF_DATASET_REPO = "mteb/ucf-crime"
HF_REPO_TYPE = "dataset"
HF_SPLIT_REPO = "jinmang2/ucf_crime"
HF_CACHE_DIR = Path("D:/huggingface_cache/ucf-crime")

TRAIN_SPLIT_FILES = [
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_001.txt",
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_002.txt",
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_003.txt",
    "UCF_Crimes-Train-Test-Split/Action_Recognition_splits/train_004.txt",
]

CLASSES: Dict[str, dict] = {
    "Abuse": {"dest_folder": "Abuse", "hf_folder": "videos/Abuse", "ucf_prefix": "Abuse", "use_train_split": True},
    "Arrest": {"dest_folder": "Arrest", "hf_folder": "videos/Arrest", "ucf_prefix": "Arrest", "use_train_split": True},
    "Arson": {"dest_folder": "Arson", "hf_folder": "videos/Arson", "ucf_prefix": "Arson", "use_train_split": True},
    "Assault": {"dest_folder": "Assault", "hf_folder": "videos/Assault", "ucf_prefix": "Assault", "use_train_split": True},
    "Burglary": {"dest_folder": "Burglary", "hf_folder": "videos/Burglary", "ucf_prefix": "Burglary", "use_train_split": True},
    "Explosion": {"dest_folder": "Explosion", "hf_folder": "videos/Explosion", "ucf_prefix": "Explosion", "use_train_split": True},
    "Fighting": {"dest_folder": "Fighting", "hf_folder": "videos/Fighting", "ucf_prefix": "Fighting", "use_train_split": True},
    "NormalVideos": {"dest_folder": "NormalVideos", "hf_folder": "videos/Training_Normal", "ucf_prefix": "Normal_Videos", "use_train_split": False},
    "RoadAccidents": {"dest_folder": "RoadAccidents", "hf_folder": "videos/RoadAccidents", "ucf_prefix": "RoadAccidents", "use_train_split": True},
    "Robbery": {"dest_folder": "Robbery", "hf_folder": "videos/Robbery", "ucf_prefix": "Robbery", "use_train_split": True},
    "Shooting": {"dest_folder": "Shooting", "hf_folder": "videos/Shooting", "ucf_prefix": "Shooting", "use_train_split": True},
    "Shoplifting": {"dest_folder": "Shoplifting", "hf_folder": "videos/Shoplifting", "ucf_prefix": "Shoplifting", "use_train_split": True},
    "Stealing": {"dest_folder": "Stealing", "hf_folder": "videos/Stealing", "ucf_prefix": "Stealing", "use_train_split": True},
    "Vandalism": {"dest_folder": "Vandalism", "hf_folder": "videos/Vandalism", "ucf_prefix": "Vandalism", "use_train_split": True},
}

PROTECTED_LOCAL_FILES: Set[str] = {"Media2.mp4"}

def fetch_train_split_stems() -> Set[str]:
    from huggingface_hub import hf_hub_download
    HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    all_stems = set()
    print("\n--- FETCHING OFFICIAL UCF-CRIME TRAIN SPLIT FILES ---\n")
    for split_path in TRAIN_SPLIT_FILES:
        try:
            local = hf_hub_download(repo_id=HF_SPLIT_REPO, filename=split_path, repo_type=HF_REPO_TYPE, cache_dir=str(HF_CACHE_DIR))
            stems = _parse_split_txt(Path(local))
            all_stems.update(stems)
        except Exception as exc:
            pass
    if not all_stems:
        sys.exit(1)
    return all_stems

def _parse_split_txt(path: Path) -> Set[str]:
    stems = set()
    video_exts = {".mp4", ".avi", ".mkv", ".mov"}
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line or line.startswith("#"): continue
                token = line.split()[0].split("/")[-1]
                for ext in video_exts:
                    if token.lower().endswith(ext):
                        token = token[: -len(ext)]
                        break
                if token: stems.add(token)
    except: pass
    return stems

def list_hf_class_videos(class_name: str, cfg: dict) -> List[str]:
    from huggingface_hub import list_repo_files
    prefix = cfg["hf_folder"] + "/"
    try:
        return sorted(f for f in list_repo_files(repo_id=HF_DATASET_REPO, repo_type=HF_REPO_TYPE) 
                      if f.startswith(prefix) and Path(f).suffix.lower() in {".mp4", ".avi", ".mkv"})
    except: return []

Plan = Dict[str, List[Tuple[str, str, bool]]]

def build_download_plan(train_stems: Set[str]) -> Plan:
    plan: Plan = {}
    for class_name, cfg in CLASSES.items():
        if cfg["use_train_split"]:
            prefix = cfg["ucf_prefix"]
            class_stems = sorted(s for s in train_stems if s.startswith(prefix))
            selected_stems = class_stems[:VIDEOS_PER_CLASS]
            entries = [(f"{cfg['hf_folder']}/{stem}.mp4", f"{stem}.mp4", True) for stem in selected_stems]
        else:
            hf_files = list_hf_class_videos(class_name, cfg)
            entries = []
            for hf_path in hf_files:
                filename = Path(hf_path).name
                if filename in PROTECTED_LOCAL_FILES: continue
                entries.append((hf_path, filename, True))
                if len(entries) >= VIDEOS_PER_CLASS: break
        plan[class_name] = entries
    return plan

def print_dry_run_report(plan: Plan) -> None:
    for class_name, entries in plan.items():
        print(f"\n[CLASS: {class_name}]")
        for idx, (hf_path, filename, is_verified) in enumerate(entries, 1):
            action = "DOWNLOAD"
            if (RAW_DIR / CLASSES[class_name]["dest_folder"] / filename).exists():
                action = "SKIP (exists)"
            elif (FOCUSED_RAW_DIR / CLASSES[class_name]["dest_folder"] / filename).exists():
                action = "COPY (from focused_v1)"
            
            tag = "TRAIN ok" if is_verified else "UNVERIFIED"
            print(f"  {idx:>3} {filename:<38} {tag:>12} {action}")

def download_videos(plan: Plan) -> None:
    from huggingface_hub import hf_hub_download
    for class_name, entries in plan.items():
        dest_dir = RAW_DIR / CLASSES[class_name]["dest_folder"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        focused_dir = FOCUSED_RAW_DIR / CLASSES[class_name]["dest_folder"]
        
        # Bring in protected files first
        if class_name == "NormalVideos" and (focused_dir / "Media2.mp4").exists():
            shutil.copy2(focused_dir / "Media2.mp4", dest_dir / "Media2.mp4")

        for hf_path, filename, is_verified in entries:
            dest_file = dest_dir / filename
            if dest_file.exists(): continue
            
            focused_file = focused_dir / filename
            if focused_file.exists():
                shutil.copy2(focused_file, dest_file)
                continue
                
            cached = hf_hub_download(repo_id=HF_DATASET_REPO, filename=hf_path, repo_type=HF_REPO_TYPE, cache_dir=str(HF_CACHE_DIR))
            shutil.copy2(cached, dest_file)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()

    train_stems = fetch_train_split_stems()
    plan = build_download_plan(train_stems)

    if args.dry_run:
        print_dry_run_report(plan)
    elif args.download:
        download_videos(plan)

if __name__ == "__main__":
    main()
