"""
job_service.py  (Phase 7.4)
===========================
Asynchronous analysis jobs for the v3 app: an upload returns a job id at once, and **one worker thread**
processes jobs in FIFO order, so there is never more than one GPU job (the laptop rule).

State lives in the ``analysis_jobs`` table, so a client can keep polling across a server restart:

* queued -> running (stage: decode | features | head, progress 0..1) -> done | failed
* on start-up, jobs a previous process left in queued/running are marked failed ("server restarted") and
  their upload folders are moved to ``<UPLOAD_DIR>/_crashed/`` (nothing is deleted).

Uploads are stored under ``<UPLOAD_DIR>/<job_id>/`` (D:). Since Phase 8.1 a successfully analysed upload is
**kept** there (the console replays it) until the user deletes its history row, which deletes the video and
the snapshot together (services/incident_service.py); after a failure it is moved to ``<UPLOAD_DIR>/_failed/``.

The analysis itself is the injected ``processor(video_path, mode, progress) -> result`` (Phase 7.5 wires the
v3 inference into it; tests use a fake one). ``result`` is the app's answer JSON (docs/v3_phase7_plan.md §3).
The full result of recent jobs is kept in memory; after a restart it is rebuilt from the detections row
(``result_from_detection``).
"""

import json
import queue
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from config import Config
from database.database import get_db_connection
from services.history_service import HistoryService
from utils.logger import get_logger

logger = get_logger(__name__)

Processor = Callable[[Path, str, Callable[[str, float], None]], Dict[str, Any]]
MODES = ("fast", "accurate")
META_NAME = "_job.json"            # per-job timing record next to the kept upload


def detection_fields(result: Dict[str, Any], processing_s: float) -> Dict[str, Any]:
    """App answer -> the detections row (legacy columns + the approved v3 columns)."""
    legacy = result["legacy"]
    d = result["decision"]
    group = d.get("label") if d["tier"] == "group" else None
    model = result.get("model", {})
    return {
        "primary_prediction": legacy["Primary Prediction"],
        "detected_category": result["top3"][0]["class"],        # always the top-1 class (analytics by category)
        "confidence_score": float(legacy["Confidence Score"]),
        "mode": result["mode"],
        "model_version": f"{model.get('name')}@{str(model.get('bundle_commit', ''))[:7]}",
        "decision_tier": d["tier"],
        "group_label": group,
        "top3_json": json.dumps(result["top3"]),
        "timeline_json": json.dumps(result.get("timeline", [])),
        "duration_s": (result.get("video") or {}).get("duration_s"),
        "processing_s": round(float(processing_s), 3),
    }


def result_from_detection(row: Dict[str, Any]) -> Dict[str, Any]:
    """What can be rebuilt from a detections row (after a restart the in-memory result is gone)."""
    return {"mode": row["mode"], "model_version": row["model_version"],
            "decision": {"tier": row["decision_tier"], "group": row["group_label"]},
            "top3": json.loads(row["top3_json"] or "[]"), "timeline": json.loads(row["timeline_json"] or "[]"),
            "video": {"duration_s": row["duration_s"]}, "processing_s": row["processing_s"],
            "legacy": {"Primary Prediction": row["primary_prediction"], "Detected Category": row["detected_category"],
                       "Confidence Score": row["confidence_score"]},
            "partial": True}


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class JobQueue:
    def __init__(self, processor: Processor, db_path: Optional[str] = None, upload_dir: Optional[str] = None,
                 on_done: Optional[Callable[[str, Dict[str, Any], int], None]] = None, start: bool = True,
                 snapshot_dir: Optional[str] = None, on_idle: Optional[Callable[[], Any]] = None,
                 idle_poll_s: float = 30.0) -> None:
        self.processor = processor
        # Phase 8.5: called by the worker between jobs, only when no job is waiting (e.g. engine.unload_idle).
        # It runs with the queue lock held, so no job can be queued while it works.
        self.on_idle = on_idle
        self.idle_poll_s = idle_poll_s
        self.db_path = db_path
        self.upload_dir = Path(upload_dir or Config.UPLOAD_DIR)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        self.snapshot_dir = Path(snapshot_dir or Config.SNAPSHOT_DIR)
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        self.on_done = on_done                       # e.g. alerts; called after the detection row is saved
        self._q: "queue.Queue[Optional[str]]" = queue.Queue()
        self._pending: list = []
        self._lock = threading.Lock()
        self._results: Dict[str, Dict[str, Any]] = {}
        self._thread: Optional[threading.Thread] = None
        self.recovered = self.recover()
        if start:
            self.start()

    # ------------------------------------------------------------------ db helpers
    def _update(self, job_id: str, **fields: Any) -> None:
        sets = ", ".join(f"{k} = ?" for k in fields)
        with get_db_connection(self.db_path) as conn:
            conn.execute(f"UPDATE analysis_jobs SET {sets} WHERE id = ?", (*fields.values(), job_id))
            conn.commit()

    def recover(self) -> int:
        """Mark jobs left unfinished by a previous process as failed; move their uploads to _crashed/."""
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute("SELECT id FROM analysis_jobs WHERE status IN ('queued', 'running')").fetchall()
            conn.execute("UPDATE analysis_jobs SET status = 'failed', error = ?, finished_at = ? "
                         "WHERE status IN ('queued', 'running')", ("server restarted before the job finished", _now()))
            conn.commit()
        for r in rows:
            self._move_upload(r["id"], "_crashed")
        if rows:
            logger.warning(f"Marked {len(rows)} unfinished job(s) from a previous run as failed.")
        return len(rows)

    def _move_upload(self, job_id: str, where: str) -> None:
        src = self.upload_dir / job_id
        if src.exists():
            dst = self.upload_dir / where / job_id
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    # ------------------------------------------------------------------ public API
    def start(self) -> None:
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(target=self._worker, name="v3-analysis-worker", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 30.0) -> None:
        self._q.put(None)
        if self._thread is not None:
            self._thread.join(timeout)

    def submit(self, save: Callable[[Path], None], filename: str, mode: str) -> str:
        """``save(dest_path)`` writes the upload (e.g. werkzeug FileStorage.save). Returns the job id."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        job_id = uuid.uuid4().hex
        folder = self.upload_dir / job_id
        folder.mkdir(parents=True)
        save(folder / filename)
        with get_db_connection(self.db_path) as conn:
            conn.execute("INSERT INTO analysis_jobs (id, filename, mode, status, stage, progress, created_at) "
                         "VALUES (?, ?, ?, 'queued', NULL, 0, ?)", (job_id, filename, mode, _now()))
            conn.commit()
        with self._lock:
            self._pending.append(job_id)
        self._q.put(job_id)
        logger.info(f"Job {job_id} queued ({mode}, {filename}).")
        return job_id

    def counts(self) -> Dict[str, Any]:
        """Queue state for the status bar: jobs waiting, the running job (if any)."""
        with get_db_connection(self.db_path) as conn:
            running = conn.execute("SELECT id, filename, mode, stage, progress, started_at FROM analysis_jobs "
                                   "WHERE status = 'running' ORDER BY started_at LIMIT 1").fetchone()
            queued = conn.execute("SELECT COUNT(*) FROM analysis_jobs WHERE status = 'queued'").fetchone()[0]
        return {"queued": int(queued), "running": dict(running) if running else None}

    def recent(self, limit: int = 20) -> list:
        """Newest jobs first (queue box, resume after a page reload). No results, no paths."""
        with get_db_connection(self.db_path) as conn:
            rows = conn.execute("SELECT id, filename, mode, status, stage, progress, error, detection_id, created_at, "
                                "started_at, finished_at FROM analysis_jobs ORDER BY created_at DESC, rowid DESC "
                                "LIMIT ?", (int(limit),)).fetchall()
        out = [dict(r) for r in rows]
        with self._lock:
            for j in out:
                j["position_in_queue"] = (self._pending.index(j["id"]) + 1) if j["id"] in self._pending else None
        return out

    def _write_meta(self, job_id: str, mode: str, result: Dict[str, Any]) -> None:
        """``<job folder>/_job.json``: timing facts the detections row has no column for (whether the job paid
        the model load), so the Analyze page can report warm run times only. Deleted with the video."""
        timing = result.get("timing_s") or {}
        snap = {k: v for k, v in (result.get("snapshot") or {}).items() if k not in ("path", "url")}
        meta = {"mode": mode, "processing_s": result["processing_s"], "timing_s": timing,
                "model_loaded_in_job": bool(timing.get("model_loaded_in_job", False)),
                # answer details the detections row has no column for (incident page, export; since 8.3)
                "binary": result.get("binary"), "decision": result.get("decision"), "groups": result.get("groups"),
                "peak": result.get("peak"), "video": result.get("video"), "snapshot": snap or None,
                "model": result.get("model")}
        try:
            (self.upload_dir / job_id / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
        except OSError:
            logger.warning(f"Could not write {META_NAME} for job {job_id}", exc_info=True)

    def snapshot_path(self, job_id: str) -> Optional[Path]:
        p = self.snapshot_dir / f"{job_id}.jpg"
        return p if p.exists() else None

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        with get_db_connection(self.db_path) as conn:
            row = conn.execute("SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return None
            job = dict(row)
            det = None
            if job["detection_id"] is not None:
                det = conn.execute("SELECT * FROM detections WHERE id = ?", (job["detection_id"],)).fetchone()
        with self._lock:
            job["position_in_queue"] = (self._pending.index(job_id) + 1) if job_id in self._pending else None
        if job["status"] == "done":
            job["result"] = self._results.get(job_id) or (result_from_detection(dict(det)) if det else None)
        return job

    # ------------------------------------------------------------------ worker
    def _idle(self) -> None:
        if self.on_idle is None:
            return
        with self._lock:
            if self._pending or not self._q.empty():
                return
            try:
                self.on_idle()
            except Exception:  # noqa: BLE001 -- an unload failure must not stop the worker
                logger.error("on_idle hook failed", exc_info=True)

    def _worker(self) -> None:
        while True:
            try:
                job_id = self._q.get(timeout=self.idle_poll_s if self.on_idle else None)
            except queue.Empty:
                self._idle()
                continue
            if job_id is None:
                return
            with self._lock:
                if job_id in self._pending:
                    self._pending.remove(job_id)
            self._run(job_id)

    def _run(self, job_id: str) -> None:
        with get_db_connection(self.db_path) as conn:
            row = dict(conn.execute("SELECT * FROM analysis_jobs WHERE id = ?", (job_id,)).fetchone())
        path = self.upload_dir / job_id / row["filename"]
        self._update(job_id, status="running", started_at=_now(), stage="decode", progress=0.0)
        t0 = time.time()

        def progress(stage: str, frac: float) -> None:
            self._update(job_id, stage=stage, progress=round(float(frac), 3))

        try:
            result = self.processor(path, row["mode"], progress)
            jpeg = result.pop("_snapshot_jpeg", None)
            if jpeg:
                snap = self.snapshot_dir / f"{job_id}.jpg"
                snap.write_bytes(jpeg)
                result.setdefault("snapshot", {})
                result["snapshot"].update({"path": str(snap), "url": f"/api/v3/jobs/{job_id}/snapshot"})
            fields = detection_fields(result, time.time() - t0)
            det_id = HistoryService.save_detection(row["filename"],
                                                   fields.pop("primary_prediction"), fields.pop("detected_category"),
                                                   fields.pop("confidence_score"), db_path=self.db_path, **fields)
            if det_id is None:
                raise RuntimeError("could not save the detection row")
            result["processing_s"] = round(time.time() - t0, 3)
            result["filename"] = row["filename"]
            self._write_meta(job_id, row["mode"], result)
            self._results[job_id] = result
            self._update(job_id, status="done", stage=None, progress=1.0, detection_id=det_id, finished_at=_now())
            logger.info(f"Job {job_id} done in {time.time() - t0:.1f}s (detection {det_id}).")
            if self.on_done is not None:
                try:
                    self.on_done(job_id, result, det_id)
                except Exception:  # noqa: BLE001 -- an alert failure must not fail the analysis
                    logger.error(f"on_done hook failed for job {job_id}", exc_info=True)
        except Exception as exc:  # noqa: BLE001 -- recorded on the job, the worker keeps running
            logger.error(f"Job {job_id} failed: {exc}", exc_info=True)
            self._update(job_id, status="failed", error=f"{type(exc).__name__}: {exc}", finished_at=_now())
            self._move_upload(job_id, "_failed")
