"""
download_ucf_crime.py
=====================
Phase 1 of VioDetect v3: assemble the UCF-Crime video corpus on D: and write
a per-video manifest.

What it gets
------------
* all 950 anomaly videos (13 crime classes)            -- mteb/ucf-crime
* all 150 Testing_Normal videos (Anomaly_Test negatives) -- mteb/ucf-crime
* N Training_Normal videos (default 300, MIL negatives)  -- mteb/ucf-crime
* Normal_Videos_for_Event_Recognition (AR-fold Normals)  -- jinmang2/ucf_crime zip

How
---
1. Lists the Hub repos at pinned revisions (sizes + LFS SHA-256 per file).
2. Reuses videos already on D: (old experiment raw folders, old HF cache) when
   their SHA-256 matches the Hub -- by hard link, so no extra disk space and
   the original files are untouched.
3. Downloads the rest (resumable ``.part`` files, retries, SHA-256 verified).
4. Probes every video with OpenCV (fps, frame count, duration, size, decodability).
5. Writes ``data/manifest.json`` + ``data/manifest.csv``.

Re-running is safe: verified files are skipped, hashes/probes are cached in
``data/download_state.json``, and interrupted downloads resume.

Usage (from backend/, inside venv-v3)::

    venv-v3\\Scripts\\python training\\v3\\data\\download_ucf_crime.py --dry-run
    venv-v3\\Scripts\\python training\\v3\\data\\download_ucf_crime.py
"""

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import (  # noqa: E402
    BACKEND_DIR, DATA_DIR, LOGS_DIR, RAW_DIR, SEED, get_logger, setup_env,
)

setup_env()

import requests  # noqa: E402

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.data.ucf_splits import (  # noqa: E402
    ANOMALY_CLASSES, EVENT_NORMAL_ZIP, NORMAL_CLASS, SPLIT_REPO, SPLIT_REVISION, VIDEO_REPO,
    VIDEO_REVISION, fetch_split_files, load_anomaly_split, load_ar_folds, load_temporal_annotations,
    make_video_id,
)

ARCHIVE_DIR = DATA_DIR / "archives"
STATE_PATH = DATA_DIR / "download_state.json"
MANIFEST_JSON = DATA_DIR / "manifest.json"
MANIFEST_CSV = DATA_DIR / "manifest.csv"
HUB_LISTING_PATH = DATA_DIR / "hub_listing.json"

# Places where earlier experiments left UCF-Crime videos on D:
LOCAL_SEARCH_ROOTS = [
    BACKEND_DIR / "training" / "experiments",
    Path(r"D:\huggingface_cache\ucf-crime"),
]
V2_MANIFEST = BACKEND_DIR / "training" / "experiments" / "full14_expanded" / "dataset_v2_manifest.json"

VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
CHUNK = 8 * 1024 * 1024
DISK_MARGIN_BYTES = 10 * 1024 ** 3

log = get_logger("download_ucf_crime", LOGS_DIR / "download_ucf_crime.log")


# ---------------------------------------------------------------------------
# State (hash + probe cache), shared across threads
# ---------------------------------------------------------------------------

class State:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data = {"hashes": {}, "probes": {}, "train_normal_selection": None}
        if path.exists():
            self.data.update(json.loads(path.read_text(encoding="utf-8")))

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(self.data, indent=1), encoding="utf-8")
            os.replace(tmp, self.path)

    def sha256(self, path: Path) -> str:
        """SHA-256 of a file, cached by (path, size, mtime)."""
        st = path.stat()
        key = str(path.resolve())
        with self.lock:
            hit = self.data["hashes"].get(key)
        if hit and hit["size"] == st.st_size and hit["mtime"] == st.st_mtime:
            return hit["sha256"]
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            for block in iter(lambda: fh.read(CHUNK), b""):
                h.update(block)
        digest = h.hexdigest()
        with self.lock:
            self.data["hashes"][key] = {"size": st.st_size, "mtime": st.st_mtime, "sha256": digest}
        return digest

    def renamed(self, old: Path, new: Path) -> None:
        """Carry a cached hash over after os.replace(old, new), avoiding a re-hash."""
        with self.lock:
            hit = self.data["hashes"].pop(str(old.resolve()), None)
        if hit:
            st = new.stat()
            with self.lock:
                self.data["hashes"][str(new.resolve())] = {**hit, "mtime": st.st_mtime}


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------

@dataclass
class Target:
    video_id: str
    class_name: str
    collection: str
    filename: str
    dest: Path
    hub_repo: str
    hub_path: str
    size: Optional[int] = None          # None for zip members (unknown until extracted)
    sha256: Optional[str] = None        # Hub LFS hash; None for zip members
    source: str = "pending"             # verified | reused | downloaded | extracted | missing
    notes: List[str] = field(default_factory=list)


def hub_listing(repo: str, revision: str) -> List[dict]:
    url = f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"
    resp = requests.get(url, headers=_auth_headers(), timeout=120)
    resp.raise_for_status()
    return resp.json()["siblings"]


def _auth_headers() -> Dict[str, str]:
    token = os.environ.get("HF_TOKEN")
    return {"Authorization": f"Bearer {token}"} if token else {}


def _resolve_url(repo: str, revision: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"


def find_local_candidates() -> Dict[str, List[Path]]:
    """filename -> local video files with that name (outside the v3 raw dir)."""
    found: Dict[str, List[Path]] = {}
    for root in LOCAL_SEARCH_ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.suffix.lower() in VIDEO_EXTS and p.is_file():
                found.setdefault(p.name, []).append(p)
    return found


def build_targets(siblings: List[dict], n_train_normal: int, state: State,
                  local: Dict[str, List[Path]]) -> List[Target]:
    anomaly_split = load_anomaly_split()
    targets: List[Target] = []
    train_normal_pool: List[Target] = []

    for s in siblings:
        path = s["rfilename"]
        parts = path.split("/")
        if len(parts) != 3 or parts[0] != "videos" or Path(path).suffix.lower() not in VIDEO_EXTS:
            continue
        folder, filename = parts[1], parts[2]
        stem = filename.rsplit(".", 1)[0]
        lfs = s.get("lfs") or {}
        common = dict(filename=filename, hub_repo=VIDEO_REPO, hub_path=path,
                      size=s.get("size"), sha256=lfs.get("sha256"))

        if folder in ANOMALY_CLASSES:
            targets.append(Target(video_id=make_video_id("anomaly", stem), class_name=folder,
                                  collection="anomaly", dest=RAW_DIR / folder / filename, **common))
        elif folder == "Testing_Normal":
            targets.append(Target(video_id=make_video_id("test_normal", stem), class_name=NORMAL_CLASS,
                                  collection="test_normal",
                                  dest=RAW_DIR / NORMAL_CLASS / "test_normal" / filename, **common))
        elif folder == "Training_Normal":
            vid = make_video_id("train_normal", stem)
            if anomaly_split.get(vid) != "train":
                continue
            train_normal_pool.append(Target(video_id=vid, class_name=NORMAL_CLASS, collection="train_normal",
                                            dest=RAW_DIR / NORMAL_CLASS / "train_normal" / filename, **common))

    # Training_Normal sample: frozen on first run so it never changes afterwards.
    selection = state.data.get("train_normal_selection")
    if selection is None or len(selection) != n_train_normal:
        def already_local(t: Target) -> bool:
            return t.dest.exists() or any(p.stat().st_size == t.size for p in local.get(t.filename, []))
        pool = sorted(train_normal_pool, key=lambda t: t.video_id)
        preferred = [t for t in pool if already_local(t)]
        rest = [t for t in pool if not already_local(t)]
        random.Random(SEED).shuffle(rest)
        chosen = (preferred + rest)[:n_train_normal]
        selection = sorted(t.video_id for t in chosen)
        state.data["train_normal_selection"] = selection
        log.info(f"Training_Normal selection frozen: {len(selection)} videos "
                 f"({min(len(preferred), n_train_normal)} already on disk, rest seeded random, seed={SEED}).")
    chosen_ids = set(selection)
    targets.extend(t for t in train_normal_pool if t.video_id in chosen_ids)
    return targets


# ---------------------------------------------------------------------------
# Reuse / download
# ---------------------------------------------------------------------------

def link_or_copy(src: Path, dest: Path) -> str:
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
        return "hardlink"
    except OSError:
        shutil.copy2(src, dest)
        return "copy"


def verify_or_reuse(t: Target, state: State, local: Dict[str, List[Path]]) -> None:
    if t.dest.exists():
        if t.dest.stat().st_size == t.size and state.sha256(t.dest) == t.sha256:
            t.source = "verified"
            return
        bad = t.dest.with_suffix(t.dest.suffix + ".corrupt")
        log.warning(f"Checksum mismatch, moving aside: {t.dest} -> {bad.name}")
        os.replace(t.dest, bad)
    for cand in local.get(t.filename, []):
        if cand.stat().st_size != t.size:
            continue
        if state.sha256(cand) == t.sha256:
            how = link_or_copy(cand, t.dest)
            t.source = "reused"
            t.notes.append(f"reused via {how} from {cand}")
            return


def download(t: Target, state: State, repo: str = VIDEO_REPO, revision: str = VIDEO_REVISION,
             retries: int = 5) -> None:
    url = _resolve_url(repo, revision, t.hub_path)
    part = t.dest.with_suffix(t.dest.suffix + ".part")
    t.dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = _auth_headers()
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416:      # already complete
                    pass
                else:
                    r.raise_for_status()
                    mode = "ab" if (have and r.status_code == 206) else "wb"
                    with open(part, mode) as fh:
                        for block in r.iter_content(CHUNK):
                            fh.write(block)
            if part.stat().st_size != t.size:
                raise IOError(f"size {part.stat().st_size} != expected {t.size}")
            if state.sha256(part) != t.sha256:
                part.unlink()
                raise IOError("SHA-256 mismatch (partial file discarded)")
            os.replace(part, t.dest)
            state.renamed(part, t.dest)
            t.source = "downloaded"
            return
        except Exception as exc:  # network errors, truncated streams, bad hashes
            wait = min(60, 5 * attempt)
            log.warning(f"[{t.video_id}] attempt {attempt}/{retries} failed: {exc}. Retrying in {wait}s.")
            time.sleep(wait)
    t.source = "missing"
    t.notes.append("download failed after retries")


def fetch_event_normals(state: State, dry_run: bool) -> List[Target]:
    """Download + verify the Event-Recognition Normal zip, extract its videos."""
    listing = {s["rfilename"]: s for s in hub_listing(SPLIT_REPO, SPLIT_REVISION)}
    meta = listing[EVENT_NORMAL_ZIP]
    zip_target = Target(video_id="_archive_event_normal", class_name=NORMAL_CLASS, collection="archive",
                        filename=EVENT_NORMAL_ZIP, dest=ARCHIVE_DIR / EVENT_NORMAL_ZIP, hub_repo=SPLIT_REPO,
                        hub_path=EVENT_NORMAL_ZIP, size=meta.get("size"), sha256=(meta.get("lfs") or {}).get("sha256"))
    if dry_run:
        have = zip_target.dest.exists()
        log.info(f"[dry-run] event-normal zip: {'present' if have else 'to download'} "
                 f"({zip_target.size / 1e9:.2f} GB)")
        return []

    verify_or_reuse(zip_target, state, {})
    if zip_target.source != "verified":
        log.info(f"Downloading {EVENT_NORMAL_ZIP} ({zip_target.size / 1e9:.2f} GB)...")
        download(zip_target, state, repo=SPLIT_REPO, revision=SPLIT_REVISION)
    if zip_target.source == "missing":
        log.error("Event-Recognition Normal zip could not be downloaded.")
        return []

    out_dir = RAW_DIR / NORMAL_CLASS / "event_normal"
    targets: List[Target] = []
    with zipfile.ZipFile(zip_target.dest) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name
            if info.is_dir() or Path(name).suffix.lower() not in VIDEO_EXTS:
                continue
            stem = name.rsplit(".", 1)[0]
            dest = out_dir / name
            t = Target(video_id=make_video_id("event_normal", stem), class_name=NORMAL_CLASS,
                       collection="event_normal", filename=name, dest=dest, hub_repo=SPLIT_REPO,
                       hub_path=f"{EVENT_NORMAL_ZIP}::{info.filename}", size=info.file_size)
            if not (dest.exists() and dest.stat().st_size == info.file_size):
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_suffix(dest.suffix + ".part")
                with zf.open(info) as src, open(part, "wb") as dst:
                    shutil.copyfileobj(src, dst, CHUNK)
                os.replace(part, dest)
                t.source = "extracted"
            else:
                t.source = "verified"
            t.sha256 = state.sha256(dest)      # zip CRC already checked by zipfile on read
            targets.append(t)
    log.info(f"Event-Recognition Normals ready: {len(targets)} videos.")
    return targets


# ---------------------------------------------------------------------------
# Probing + manifest
# ---------------------------------------------------------------------------

def probe_video(path: Path) -> dict:
    import cv2
    info = {"probe_ok": False, "probe_error": None, "fps": None, "frame_count": None,
            "duration_sec": None, "width": None, "height": None, "fourcc": None}
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            info["probe_error"] = "cannot open"
            return info
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        code = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        info.update(fps=round(fps, 3), frame_count=n,
                    width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
                    fourcc="".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or None,
                    duration_sec=round(n / fps, 2) if fps > 0 else None)
        if n <= 0 or fps <= 0:
            info["probe_error"] = "zero frames or fps"
            return info
        ok_first, _ = cap.read()
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, n - 10))
        ok_last, _ = cap.read()
        if not (ok_first and ok_last):
            info["probe_error"] = f"decode failed (first={ok_first}, last={ok_last})"
            return info
        info["probe_ok"] = True
        return info
    finally:
        cap.release()


def v2_split_by_sha(state: State) -> Dict[str, str]:
    """sha256 -> V2 split ('train'/'validation'/'test') for every V2 dataset video still on disk."""
    if not V2_MANIFEST.exists():
        return {}
    out = {}
    for rec in json.loads(V2_MANIFEST.read_text(encoding="utf-8"))["videos"].values():
        src = Path(rec["source_path"])
        if src.exists():
            out[state.sha256(src)] = rec["assigned_split"]
    return out


def write_manifest(targets: List[Target], state: State) -> None:
    anomaly_split = load_anomaly_split()
    ar_folds = load_ar_folds()
    temporal = load_temporal_annotations()
    v2_by_sha = v2_split_by_sha(state)

    by_sha: Dict[str, str] = {}
    records = []
    for t in sorted(targets, key=lambda x: (CLASS_NAMES.index(x.class_name), x.video_id)):
        probe = state.data["probes"].get(t.video_id, {})
        dup = by_sha.get(t.sha256) if t.sha256 else None
        if t.sha256 and not dup:
            by_sha[t.sha256] = t.video_id
        folds = ar_folds.get(t.video_id, {})
        records.append({
            "video_id": t.video_id,
            "class_name": t.class_name,
            "class_index": CLASS_NAMES.index(t.class_name),
            "binary_label": "Non-Violent" if t.class_name == NORMAL_CLASS else "Violent",
            "collection": t.collection,
            "rel_path": t.dest.relative_to(DATA_DIR).as_posix() if t.dest.exists() else None,
            "status": t.source,
            "size_bytes": t.dest.stat().st_size if t.dest.exists() else t.size,
            "sha256": t.sha256,
            "hub_repo": t.hub_repo,
            "hub_path": t.hub_path,
            "anomaly_split": anomaly_split.get(t.video_id),
            **{f"ar_fold{k}": folds.get(k) for k in (1, 2, 3, 4)},
            "temporal_annotation": temporal.get(t.video_id),
            "v2_split": v2_by_sha.get(t.sha256),
            "duplicate_of": dup,
            **{k: probe.get(k) for k in ("fps", "frame_count", "duration_sec", "width", "height",
                                         "fourcc", "probe_ok", "probe_error")},
            "notes": "; ".join(t.notes) or None,
        })

    # Training_Normal videos that were intentionally not sampled are not "missing".
    missing_split_ids = sorted(vid for vid in (set(anomaly_split) | set(ar_folds)) - {r["video_id"] for r in records}
                               if not vid.startswith("train_normal__"))
    header = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "video_repo": f"{VIDEO_REPO}@{VIDEO_REVISION}",
        "split_repo": f"{SPLIT_REPO}@{SPLIT_REVISION}",
        "data_root": str(DATA_DIR),
        "total_videos": len(records),
        "split_entries_without_video": missing_split_ids,
    }
    MANIFEST_JSON.write_text(json.dumps({"metadata": header, "videos": records}, indent=1), encoding="utf-8")

    flat_keys = [k for k in records[0] if k != "temporal_annotation"] + ["temporal_annotation"]
    with open(MANIFEST_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=flat_keys)
        w.writeheader()
        for r in records:
            w.writerow({**r, "temporal_annotation": json.dumps(r["temporal_annotation"])
                        if r["temporal_annotation"] is not None else None})
    log.info(f"Manifest written: {MANIFEST_JSON} ({len(records)} videos)")
    if missing_split_ids:
        log.warning(f"{len(missing_split_ids)} official split entries have no video in the corpus: "
                    f"{missing_split_ids[:10]}...")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def human(n: float) -> str:
    return f"{n / 1e9:.2f} GB"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-normal", type=int, default=300, help="Training_Normal videos to sample")
    ap.add_argument("--workers", type=int, default=3, help="parallel downloads")
    ap.add_argument("--dry-run", action="store_true", help="plan only: report reuse/download sizes")
    ap.add_argument("--skip-probe", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    log.info("=" * 70)
    log.info(f"UCF-Crime v3 download | dry_run={args.dry_run} train_normal={args.train_normal} "
             f"workers={args.workers}")
    log.info(f"Data root: {DATA_DIR}")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fetch_split_files()

    state = State(STATE_PATH)
    siblings = hub_listing(VIDEO_REPO, VIDEO_REVISION)
    HUB_LISTING_PATH.write_text(json.dumps(siblings, indent=1), encoding="utf-8")

    log.info("Scanning D: for videos from earlier experiments...")
    local = find_local_candidates()
    log.info(f"Found {sum(len(v) for v in local.values())} local video files "
             f"({len(local)} distinct names).")

    targets = build_targets(siblings, args.train_normal, state, local)
    state.save()
    by_coll: Dict[str, List[Target]] = {}
    for t in targets:
        by_coll.setdefault(t.collection, []).append(t)
    for coll, ts in by_coll.items():
        log.info(f"  target {coll:<13} {len(ts):>4} videos, {human(sum(t.size for t in ts))}")

    # Reuse pass (hashing local files is the slow part; results are cached).
    log.info("Verifying existing files / reusing local copies (SHA-256)...")
    for i, t in enumerate(targets, 1):
        if args.dry_run:
            if t.dest.exists():
                t.source = "verified"
            elif any(p.stat().st_size == t.size for p in local.get(t.filename, [])):
                t.source = "reusable (size match; hash checked on real run)"
        else:
            verify_or_reuse(t, state, local)
        if i % 100 == 0:
            log.info(f"  checked {i}/{len(targets)}")
            state.save()
    state.save()

    todo = [t for t in targets if t.source in ("pending",)]
    reused = [t for t in targets if t.source != "pending"]
    need = sum(t.size for t in todo)
    free = shutil.disk_usage(DATA_DIR).free
    log.info(f"Already available: {len(reused)} videos. To download: {len(todo)} videos, {human(need)}. "
             f"Free on {DATA_DIR.drive}: {human(free)}.")

    if args.dry_run:
        fetch_event_normals(state, dry_run=True)
        for coll, ts in by_coll.items():
            dl = [t for t in ts if t.source == "pending"]
            log.info(f"  [dry-run] {coll:<13} available {len(ts) - len(dl):>4} | download {len(dl):>4} "
                     f"({human(sum(t.size for t in dl))})")
        log.info("Dry run complete. Nothing was downloaded.")
        return

    if need + DISK_MARGIN_BYTES > free:
        log.error("Not enough free disk space (need download + 10 GB margin). Aborting.")
        sys.exit(1)

    # Download pass, largest first so the ETA settles early.
    todo.sort(key=lambda t: t.size, reverse=True)
    done_bytes, done_n, start = 0, 0, time.time()
    counter_lock = threading.Lock()

    def job(t: Target) -> Target:
        t_start = time.time()
        download(t, state)
        nonlocal done_bytes, done_n
        with counter_lock:
            done_n += 1
            if t.source == "downloaded":
                done_bytes += t.size
            elapsed = time.time() - start
            rate = done_bytes / elapsed if elapsed > 0 else 0
            eta = (need - done_bytes) / rate if rate > 0 else float("nan")
            log.info(f"[{done_n}/{len(todo)}] {t.source.upper():<10} {t.class_name}/{t.filename} "
                     f"{t.size / 1e6:.1f} MB in {time.time() - t_start:.0f}s | "
                     f"{human(done_bytes)}/{human(need)} ({100 * done_bytes / max(need, 1):.0f}%) "
                     f"| {rate / 1e6:.1f} MB/s | ETA {eta / 60:.0f} min")
        if done_n % 10 == 0:
            state.save()
        return t

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(job, t) for t in todo]):
            fut.result()
    state.save()

    targets.extend(fetch_event_normals(state, dry_run=False))
    state.save()

    if not args.skip_probe:
        log.info("Probing videos (fps / frames / duration / decodability)...")
        for i, t in enumerate(targets, 1):
            if t.dest.exists() and t.video_id not in state.data["probes"]:
                state.data["probes"][t.video_id] = probe_video(t.dest)
            if i % 100 == 0:
                log.info(f"  probed {i}/{len(targets)}")
                state.save()
        state.save()

    write_manifest(targets, state)

    counts: Dict[str, int] = {}
    for t in targets:
        counts[t.source] = counts.get(t.source, 0) + 1
    bad = [t.video_id for t in targets if not state.data["probes"].get(t.video_id, {}).get("probe_ok", False)]
    log.info(f"Done in {(time.time() - t0) / 60:.1f} min. Status counts: {counts}")
    log.info(f"Videos failing probe: {len(bad)} {bad[:20]}")


if __name__ == "__main__":
    main()
