"""
incident_service.py  (Phase 8.1)
================================
What the console needs about a ``detections`` row, computed on the server so every page agrees:

* **severity** (approved 2026-12-06):
  CRITICAL = flagged violent; REVIEW = not flagged, but a crime class ranks first; CLEAR = otherwise.
* **legacy**: rows written by the old CNN app (``mode`` is NULL). Hidden from the Monitoring Wall and feed,
  shown in the Incident Log tagged LEGACY.
* **files**: since 8.1 the uploaded video stays on D: (``<UPLOAD_DIR>/<job_id>/``) until the user deletes the
  row; the peak snapshot is ``<SNAPSHOT_DIR>/<job_id>.jpg``. Deleting the row deletes both, together.
* **ground truth**: shown only when the stored video *is* a known UCF-Crime test-set video: same file name and
  same sha256 as a test row of ``training/v3/data/manifest.csv`` (names alone are ambiguous: 50
  Normal_Videos_NNN names exist in two collections).
* **timestamp_utc**: SQLite's ``CURRENT_TIMESTAMP`` is UTC; sent as ISO 8601 with ``Z`` so the browser shows
  local time.

No schema change: the detection -> job link is ``analysis_jobs.detection_id`` (Phase 7.4).
"""

import csv
import hashlib
import json
import shutil
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from database.database import get_db_connection
from utils.logger import get_logger

logger = get_logger(__name__)

NORMAL = "NormalVideos"
MANIFEST_CSV = Path(__file__).resolve().parents[1] / "training" / "v3" / "data" / "manifest.csv"


def severity(primary_prediction: Optional[str], detected_category: Optional[str]) -> str:
    """``detected_category`` is the top-1 class for v3 rows (job_service.detection_fields)."""
    if primary_prediction == "Violent":
        return "CRITICAL"
    if detected_category and detected_category != NORMAL:
        return "REVIEW"
    return "CLEAR"


def timestamp_utc(ts: Optional[str]) -> Optional[str]:
    if not ts:
        return None
    return ts.replace(" ", "T") + ("" if ts.endswith("Z") else "Z")


# ---------------------------------------------------------------------------------------------- ground truth
class GroundTruth:
    """UCF-Crime test-set lookup by (file name, size, sha256). Hashes are cached per (path, size, mtime)."""

    def __init__(self, manifest_csv: Path = MANIFEST_CSV) -> None:
        self.manifest_csv = Path(manifest_csv)
        self._by_name: Optional[Dict[str, List[Dict[str, Any]]]] = None
        self._hash_cache: Dict[tuple, str] = {}
        self._lock = threading.Lock()

    def _load(self) -> Dict[str, List[Dict[str, Any]]]:
        if self._by_name is None:
            by_name: Dict[str, List[Dict[str, Any]]] = {}
            if self.manifest_csv.exists():
                with open(self.manifest_csv, newline="", encoding="utf-8") as f:
                    for r in csv.DictReader(f):
                        if r.get("anomaly_split") != "test" or not r.get("sha256"):
                            continue
                        by_name.setdefault(Path(r["rel_path"]).name, []).append(
                            {"class": r["class_name"], "sha256": r["sha256"], "size": int(r["size_bytes"] or 0),
                             "video_id": r["video_id"]})
            else:
                logger.warning(f"Ground-truth manifest not found: {self.manifest_csv}")
            self._by_name = by_name
        return self._by_name

    def _sha256(self, path: Path) -> str:
        st = path.stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
        with self._lock:
            if key in self._hash_cache:
                return self._hash_cache[key]
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        digest = h.hexdigest()
        with self._lock:
            self._hash_cache[key] = digest
        return digest

    def lookup(self, video: Optional[Path]) -> Optional[Dict[str, str]]:
        if video is None or not video.exists():
            return None
        candidates = self._load().get(video.name, [])
        size = video.stat().st_size
        candidates = [c for c in candidates if c["size"] == size]
        if not candidates:
            return None
        digest = self._sha256(video)
        for c in candidates:
            if c["sha256"] == digest:
                return {"class": c["class"], "split": "UCF-Crime Anomaly_Test", "video_id": c["video_id"]}
        return None


GROUND_TRUTH = GroundTruth()


# ---------------------------------------------------------------------------------------------- files
class IncidentFiles:
    def __init__(self, upload_dir: Path, snapshot_dir: Path, db_path: Optional[str] = None) -> None:
        self.upload_dir = Path(upload_dir)
        self.snapshot_dir = Path(snapshot_dir)
        self.db_path = db_path

    def job_ids(self, detection_id: int) -> List[str]:
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute("SELECT id FROM analysis_jobs WHERE detection_id = ?", (detection_id,)).fetchall()
        return [r["id"] for r in rows]

    def video(self, job_id: Optional[str], filename: Optional[str] = None) -> Optional[Path]:
        if not job_id:
            return None
        folder = self.upload_dir / job_id
        if filename and (folder / filename).is_file():
            return folder / filename
        if folder.is_dir():
            files = [p for p in folder.iterdir() if p.is_file() and not p.name.startswith("_job")]
            if len(files) == 1:
                return files[0]
        return None

    def snapshot(self, job_id: Optional[str]) -> Optional[Path]:
        if not job_id:
            return None
        p = self.snapshot_dir / f"{job_id}.jpg"
        return p if p.is_file() else None

    def job_record(self, job_id: Optional[str]) -> Optional[Dict[str, Any]]:
        """``<job folder>/_job.json`` (since 8.2; answer details since 8.3), or None."""
        if not job_id:
            return None
        p = self.upload_dir / job_id / "_job.json"
        try:
            return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
        except (OSError, ValueError):
            return None

    def delete_for(self, detection_id: int) -> Dict[str, int]:
        """Delete the stored video folder(s) and snapshot(s) of one detection (the user deleted its row)."""
        out = {"videos": 0, "snapshots": 0}
        for job_id in self.job_ids(detection_id):
            folder = self.upload_dir / job_id
            if folder.is_dir():
                shutil.rmtree(folder)
                out["videos"] += 1
            snap = self.snapshot_dir / f"{job_id}.jpg"
            if snap.is_file():
                snap.unlink()
                out["snapshots"] += 1
        # unlink the jobs: clearing all history resets the id sequence, and a reused id must not inherit them
        with get_db_connection(self.db_path) as conn:
            conn.execute("UPDATE analysis_jobs SET detection_id = NULL WHERE detection_id = ?", (detection_id,))
            conn.commit()
        return out


# ---------------------------------------------------------------------------------------------- rows
INCIDENT_QUERY = """
SELECT d.*, (SELECT j.id FROM analysis_jobs j WHERE j.detection_id = d.id
             ORDER BY j.finished_at DESC LIMIT 1) AS job_id
FROM detections d
"""


def to_incident(row: Dict[str, Any], files: IncidentFiles) -> Dict[str, Any]:
    """A detections row (+ job_id) -> the JSON the console uses. Keeps every legacy key the old pages read."""
    out = {k: row.get(k) for k in ("id", "filename", "primary_prediction", "detected_category",
                                   "confidence_score", "timestamp", "mode", "model_version", "decision_tier",
                                   "group_label", "duration_s", "processing_s")}
    out["timestamp_utc"] = timestamp_utc(row.get("timestamp"))
    out["legacy"] = row.get("mode") is None
    out["severity"] = severity(row.get("primary_prediction"), row.get("detected_category"))
    out["top3"] = json.loads(row["top3_json"]) if row.get("top3_json") else None
    out["timeline"] = json.loads(row["timeline_json"]) if row.get("timeline_json") else None
    job_id = row.get("job_id")
    video = files.video(job_id, row.get("filename"))
    snap = files.snapshot(job_id)
    out["video_url"] = f"/history/{row['id']}/video" if video else None
    out["snapshot_url"] = f"/history/{row['id']}/snapshot" if snap else None
    return out


def list_incidents(files: IncidentFiles) -> List[Dict[str, Any]]:
    with get_db_connection(files.db_path) as conn:
        rows = conn.execute(INCIDENT_QUERY + " ORDER BY d.timestamp DESC, d.id DESC").fetchall()
    return [to_incident(dict(r), files) for r in rows]


def get_row(detection_id: int, files: IncidentFiles) -> Optional[Dict[str, Any]]:
    with get_db_connection(files.db_path) as conn:
        r = conn.execute(INCIDENT_QUERY + " WHERE d.id = ?", (detection_id,)).fetchone()
    return dict(r) if r else None


def get_incident(detection_id: int, files: IncidentFiles, ground_truth: Optional[GroundTruth] = None
                 ) -> Optional[Dict[str, Any]]:
    row = get_row(detection_id, files)
    if row is None:
        return None
    out = to_incident(row, files)
    rec = files.job_record(row.get("job_id"))
    # answer details not in the detections row: binary p + threshold, peak, snapshot time, video, groups.
    # None for legacy rows and for analyses before 8.3 (not recorded then).
    out["details"] = ({k: rec.get(k) for k in ("binary", "decision", "groups", "peak", "video", "snapshot",
                                               "model", "model_loaded_in_job", "timing_s", "live")} if rec else None)
    live_gt = ((rec or {}).get("live") or {}).get("ground_truth")      # simulated feed: the source video's class
    out["ground_truth"] = live_gt or (ground_truth or GROUND_TRUTH).lookup(
        files.video(row.get("job_id"), row.get("filename")))
    return out
