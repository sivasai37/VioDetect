"""
ucf_splits.py
=============
Official UCF-Crime split files and the video-ID scheme shared by every v3 script.

Split files are fetched once from the Hugging Face Hub at a pinned revision and
stored (they are tiny text files) under ``backend/training/v3/data/splits/``.

Video IDs
---------
* Anomaly videos: the file stem, e.g. ``Abuse013_x264``.
* Normal videos: ``<collection>__<stem>``, because the three Normal collections
  reuse the same naming pattern (``Normal_Videos_003_x264`` exists both as an
  Event-Recognition and as an Anomaly-Test video name).

Collections
-----------
* ``anomaly``      -- the 13 crime classes (950 videos, mteb/ucf-crime)
* ``train_normal`` -- Training_Normal_Videos_Anomaly (800, mteb/ucf-crime)
* ``test_normal``  -- Testing_Normal_Videos_Anomaly (150, mteb/ucf-crime)
* ``event_normal`` -- Normal_Videos_event, used by the Action-Recognition folds
                      (jinmang2/ucf_crime Normal_Videos_for_Event_Recognition.zip)
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.common.env import SPLITS_DIR  # noqa: E402

SPLIT_REPO = "jinmang2/ucf_crime"
SPLIT_REVISION = "6ea2a8930c6d625539b74804aa6e895c3c9d7dc5"
VIDEO_REPO = "mteb/ucf-crime"
VIDEO_REVISION = "8d783bb55269300114f9773a3c068b48a4940e4a"
EVENT_NORMAL_ZIP = "Normal_Videos_for_Event_Recognition.zip"   # lives in SPLIT_REPO
SPLIT_PREFIX = "UCF_Crimes-Train-Test-Split"

AR_FOLDS = (1, 2, 3, 4)
SPLIT_FILES = (
    [f"Action_Recognition_splits/{kind}_{fold:03d}.txt" for fold in AR_FOLDS for kind in ("train", "test")]
    + ["Action_Recognition_splits/ClassIDs.txt",
       "Anomaly_Detection_splits/Anomaly_Train.txt",
       "Anomaly_Detection_splits/Anomaly_Test.txt",
       "Temporal_Anomaly_Annotation_for_Testing_Videos.txt"]
)

NORMAL_CLASS = "NormalVideos"
NORMAL_FOLDER_TO_COLLECTION = {
    "Normal_Videos_event": "event_normal",
    "Testing_Normal_Videos_Anomaly": "test_normal",
    "Training_Normal_Videos_Anomaly": "train_normal",
}
ANOMALY_CLASSES = [c for c in CLASS_NAMES if c != NORMAL_CLASS]


def make_video_id(collection: str, stem: str) -> str:
    return stem if collection == "anomaly" else f"{collection}__{stem}"


def fetch_split_files(force: bool = False) -> None:
    """Download the official split files into SPLITS_DIR (skips existing ones)."""
    base = f"https://huggingface.co/datasets/{SPLIT_REPO}/resolve/{SPLIT_REVISION}/{SPLIT_PREFIX}"
    for rel in SPLIT_FILES:
        dest = SPLITS_DIR / rel
        if dest.exists() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        resp = requests.get(f"{base}/{rel}", timeout=60)
        resp.raise_for_status()
        dest.write_bytes(resp.content)


def _read_lines(rel: str) -> List[str]:
    path = SPLITS_DIR / rel
    if not path.exists():
        fetch_split_files()
    text = path.read_text(encoding="utf-8", errors="ignore")
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_split_entry(entry: str) -> Tuple[str, str, str]:
    """``'Abuse/Abuse013_x264.mp4'`` -> (video_id, class_name, collection)."""
    folder, filename = entry.split()[0].replace("\\", "/").split("/")[-2:]
    stem = filename.rsplit(".", 1)[0]
    if folder in NORMAL_FOLDER_TO_COLLECTION:
        collection = NORMAL_FOLDER_TO_COLLECTION[folder]
        return make_video_id(collection, stem), NORMAL_CLASS, collection
    if folder not in ANOMALY_CLASSES:
        raise ValueError(f"Unknown class folder in split entry: {entry!r}")
    return make_video_id("anomaly", stem), folder, "anomaly"


def load_anomaly_split() -> Dict[str, str]:
    """video_id -> 'train' | 'test' for the official anomaly-detection split."""
    out: Dict[str, str] = {}
    for split in ("train", "test"):
        for line in _read_lines(f"Anomaly_Detection_splits/Anomaly_{split.capitalize()}.txt"):
            video_id, _, _ = parse_split_entry(line)
            out[video_id] = split
    return out


def load_ar_folds() -> Dict[str, Dict[int, str]]:
    """video_id -> {fold: 'train' | 'test'} for the 4 Action-Recognition folds."""
    out: Dict[str, Dict[int, str]] = {}
    for fold in AR_FOLDS:
        for kind in ("train", "test"):
            for line in _read_lines(f"Action_Recognition_splits/{kind}_{fold:03d}.txt"):
                video_id, _, _ = parse_split_entry(line)
                out.setdefault(video_id, {})[fold] = kind
    return out


def ar_fold_conflicts() -> Dict[int, List[str]]:
    """fold -> video_ids listed in BOTH train and test of that fold (expected: none)."""
    out: Dict[int, List[str]] = {}
    for fold in AR_FOLDS:
        ids = {kind: {parse_split_entry(line)[0]
                      for line in _read_lines(f"Action_Recognition_splits/{kind}_{fold:03d}.txt")}
               for kind in ("train", "test")}
        out[fold] = sorted(ids["train"] & ids["test"])
    return out


def load_temporal_annotations() -> Dict[str, List[List[int]]]:
    """
    video_id -> list of [start_frame, end_frame] anomalous intervals for the
    290 Anomaly_Test videos (empty list for Normal test videos).
    """
    out: Dict[str, List[List[int]]] = {}
    for line in _read_lines("Temporal_Anomaly_Annotation_for_Testing_Videos.txt"):
        parts = line.split()
        stem = parts[0].rsplit(".", 1)[0]
        label = parts[1]
        if label == "Normal":
            video_id = make_video_id("test_normal", stem)
        else:
            video_id = make_video_id("anomaly", stem)
        frames = [int(x) for x in parts[2:6]]
        intervals = [[frames[i], frames[i + 1]] for i in (0, 2) if frames[i] >= 0 and frames[i + 1] >= 0]
        out[video_id] = intervals
    return out


def class_from_video_id(video_id: str) -> Optional[str]:
    """Best-effort class lookup from an ID (anomaly stems start with the class name)."""
    if "__" in video_id:
        return NORMAL_CLASS
    for name in sorted(ANOMALY_CLASSES, key=len, reverse=True):
        if video_id.startswith(name):
            return name
    return None


if __name__ == "__main__":
    fetch_split_files()
    an = load_anomaly_split()
    ar = load_ar_folds()
    ta = load_temporal_annotations()
    print(f"Anomaly split: {sum(v == 'train' for v in an.values())} train / {sum(v == 'test' for v in an.values())} test")
    print(f"AR folds: {len(ar)} unique videos")
    print(f"Temporal annotations: {len(ta)} videos")
