"""
live_service.py  (Phase 9.2)
============================
One live tick, from the HTTP request to the answer (docs/v3_phase9_live_plan.md):

* **Uploads first.** A tick is refused at once (``LiveBusy``) when an upload job is running **or waiting** in
  the queue, or when the GPU lock is held (another tick, or an upload that just started). Nothing is queued.
* **Fast mode only** (``V3Engine.analyze_live``), flagged with the **live threshold** (``inference/live_config``;
  not yet fitted = the fast threshold, reported as such).
* **Incidents:** on a flagged tick, at most one incident per camera per ``ALERT_COOLDOWN_S`` (60 s). The window
  is written as an H.264 MP4 (PyAV ``libx264``, plays in browsers) plus the peak JPEG, in the same folders as
  uploads, with an ``analysis_jobs`` row and a ``_job.json`` marked ``live`` (kept out of the upload timing
  statistics). Alerts go through the normal rules (``on_job_done``); simulated feeds say "[SIMULATED]".
* **Privacy:** frames live in memory for the duration of the request only; nothing is stored unless an
  incident is created.
* **Tick log (9.5):** with ``VIODETECT_LIVE_TICK_LOG=<path>`` every tick (answered, busy or refused) appends one JSON
  line of numbers and labels only (never frames): source, kind, test video id, p, threshold, flagged, incident,
  server timings, and capture end -> response time (``capture_end_ms`` is the browser's clock; on the same machine
  it is the server's clock too).
"""

import json
import re
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from config import Config
from database.database import get_db_connection
from inference import live_frames as lf
from inference.live_config import live_threshold
from services.history_service import HistoryService
from services.job_service import META_NAME, detection_fields
from services.v3_engine import LiveBusy, legacy_block, on_job_done
from utils.logger import get_logger

logger = get_logger(__name__)

SOURCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 _.-]{0,39}$")
KINDS = ("webcam", "sim")
CLIP_NAME = "clip.mp4"


def write_clip(frames: np.ndarray, fps: float, path: Path) -> None:
    """uint8 RGB [N, H, W, 3] -> H.264 MP4 (yuv420p, faststart) that browsers play."""
    import av
    h, w = frames.shape[1] // 2 * 2, frames.shape[2] // 2 * 2          # yuv420p needs even sizes
    with av.open(str(path), "w", options={"movflags": "+faststart"}) as out:
        st = out.add_stream("libx264", rate=max(1, int(round(fps))))
        st.width, st.height, st.pix_fmt = w, h, "yuv420p"
        st.options = {"crf": "23", "preset": "veryfast"}
        for f in frames:
            for pkt in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(f[:h, :w]), format="rgb24")):
                out.mux(pkt)
        for pkt in st.encode():
            out.mux(pkt)


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


class LiveService:
    def __init__(self, engine, queue, cooldown_s: Optional[float] = None,
                 clock: Callable[[], float] = time.monotonic,
                 alert_hook: Callable[[str, Dict[str, Any], int], None] = on_job_done,
                 tick_log: Optional[str] = None, wall: Callable[[], float] = time.time) -> None:
        self.engine, self.queue = engine, queue
        self.tick_log = Config.LIVE_TICK_LOG if tick_log is None else tick_log
        self.wall = wall
        self.cooldown_s = Config.ALERT_COOLDOWN_S if cooldown_s is None else float(cooldown_s)
        self.clock = clock
        self.alert_hook = alert_hook
        self._last_incident: Dict[str, float] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ policy
    def busy_reason(self) -> Optional[str]:
        """"upload_running" / "upload_waiting" when the upload queue has work (uploads first), else None."""
        c = self.queue.counts()
        if c.get("running"):
            return "upload_running"
        if c.get("queued"):
            return "upload_waiting"
        return None

    def _cooldown_ok(self, source: str) -> bool:
        now = self.clock()
        with self._lock:
            last = self._last_incident.get(source)
            if last is not None and now - last < self.cooldown_s:
                return False
            self._last_incident[source] = now
            return True

    # ------------------------------------------------------------------ tick log (9.5)
    def _log_tick(self, row: Dict[str, Any]) -> None:
        if not self.tick_log:
            return
        try:
            with self._lock, open(self.tick_log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError as exc:                                   # a log failure must not fail the tick
            logger.warning(f"Live tick log not written: {exc}")

    def _tick_row(self, status: str, source: Any, kind: Any, sim: Optional[Dict[str, Any]],
                  timestamps_ms: Sequence[float]) -> Dict[str, Any]:
        now_ms = self.wall() * 1000.0
        try:
            end = float(timestamps_ms[-1]) if len(timestamps_ms) else None
        except (TypeError, ValueError):
            end = None
        return {"server_ms": round(now_ms, 1), "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now_ms / 1000)),
                "status": status, "source": source if isinstance(source, str) else None,
                "kind": kind if isinstance(kind, str) else None, "sim_video_id": (sim or {}).get("video_id"),
                "capture_end_ms": end, "capture_end_to_response_ms": round(now_ms - end, 1) if end is not None else None}

    # ------------------------------------------------------------------ one tick
    def analyze(self, blobs: Sequence[bytes], timestamps_ms: Sequence[float], source: str, kind: str,
                sim: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Raises ``LiveBusy`` (-> 409), ``lf.LiveInputError`` / ``ValueError`` (-> 400). Logged if enabled."""
        try:
            out = self._analyze(blobs, timestamps_ms, source, kind, sim)
        except LiveBusy as exc:
            self._log_tick({**self._tick_row("busy", source, kind, sim, timestamps_ms), "busy": str(exc) or "gpu_busy"})
            raise
        except (lf.LiveInputError, ValueError) as exc:
            self._log_tick({**self._tick_row("refused", source, kind, sim, timestamps_ms), "error": str(exc)[:200]})
            raise
        t = out.get("timing_s") or {}
        self._log_tick({**self._tick_row("ok", source, kind, sim, timestamps_ms),
                        "p": round(out["p_anomalous"], 6), "threshold": out["threshold"], "flagged": out["flagged"],
                        "incident": out["incident"], "incident_id": out["incident_id"], "frames": out["frames"],
                        "window_s": out["window_s"], "capture_start_ms": float(timestamps_ms[0]),
                        "server_s": {k: t.get(k) for k in ("decode", "features", "head", "total")}})
        return out

    def _analyze(self, blobs: Sequence[bytes], timestamps_ms: Sequence[float], source: str, kind: str,
                 sim: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not isinstance(source, str) or not SOURCE_RE.match(source):
            raise ValueError("source: 1-40 letters, digits, space, _ . - (starting with a letter or digit)")
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        reason = self.busy_reason()
        if reason:
            raise LiveBusy(reason)
        try:
            ans = self.engine.analyze_live(blobs, timestamps_ms)
        except LiveBusy:
            raise LiveBusy("gpu_busy")

        b = ans["binary"]
        lt = live_threshold(float(b["threshold"]))
        p = float(b["p_anomalous"])
        flagged = p >= lt["threshold"]
        ans["binary"] = {**b, "threshold": lt["threshold"], "violent": flagged, "fast_threshold": b["threshold"],
                         "threshold_fitted": lt["fitted"]}
        ans["legacy"] = legacy_block(ans)
        simulated = kind == "sim"
        ans["live"] = {**ans.get("live", {}), "source": source, "kind": kind, "simulated": simulated,
                       "capture_start_ms": float(timestamps_ms[0]), "capture_end_ms": float(timestamps_ms[-1]),
                       "threshold_source": lt["source"],
                       **({"sim_video_id": sim.get("video_id"), "ground_truth": sim.get("ground_truth")} if sim else {})}

        incident_id, incident = None, None
        if flagged:
            if self._cooldown_ok(source):
                incident_id = self._create_incident(ans, blobs, timestamps_ms)
                incident = "created"
            else:
                incident = "cooldown"
        return {"source": source, "kind": kind, "simulated": simulated, "p_anomalous": p,
                "threshold": lt["threshold"], "threshold_fitted": lt["fitted"], "threshold_source": lt["source"],
                "flagged": flagged, "top3": ans["top3"], "timeline": ans.get("timeline", []),
                "peak": ans.get("peak"), "window_s": ans["live"].get("window_s"), "frames": len(blobs),
                "timing_s": ans.get("timing_s"), "incident": incident, "incident_id": incident_id}

    # ------------------------------------------------------------------ incident
    def _create_incident(self, ans: Dict[str, Any], blobs: Sequence[bytes], timestamps_ms: Sequence[float]) -> int:
        live = ans["live"]
        job_id = uuid.uuid4().hex
        folder = Path(self.queue.upload_dir) / job_id
        folder.mkdir(parents=True)
        frames = lf.decode_jpegs(blobs)
        span = (float(timestamps_ms[-1]) - float(timestamps_ms[0])) / 1000.0
        fps = (len(blobs) - 1) / span if span > 0 else 8.0
        write_clip(frames, fps, folder / CLIP_NAME)
        snap_path = Path(self.queue.snapshot_dir) / f"{job_id}.jpg"
        peak_i = int(live.get("peak_frame", len(blobs) // 2))
        snap_path.write_bytes(blobs[peak_i])

        label = "simulated" if live["simulated"] else "live"
        display = f"{live['source']} · {label}"
        timing = ans.get("timing_s") or {}
        ans["video"] = {"duration_s": live.get("window_s"), "fps": round(fps, 2), "frames": len(blobs)}
        ans["snapshot"] = {"path": str(snap_path), "t": round(peak_i / fps, 2) if fps else None}
        ans["filename"] = display
        processing_s = float(timing.get("total") or 0.0)
        fields = detection_fields(ans, processing_s)
        det_id = HistoryService.save_detection(display, fields.pop("primary_prediction"), fields.pop("detected_category"),
                                               fields.pop("confidence_score"), db_path=self.queue.db_path, **fields)
        if det_id is None:
            raise RuntimeError("could not save the live detection row")
        now = _now()
        with get_db_connection(self.queue.db_path) as conn:
            conn.execute("INSERT INTO analysis_jobs (id, filename, mode, status, stage, progress, detection_id, "
                         "created_at, started_at, finished_at) VALUES (?, ?, 'fast', 'done', NULL, 1, ?, ?, ?, ?)",
                         (job_id, display, det_id, now, now, now))
            conn.commit()
        meta = {"mode": "fast", "processing_s": processing_s, "timing_s": timing, "model_loaded_in_job": False,
                "binary": ans.get("binary"), "decision": ans.get("decision"), "groups": ans.get("groups"),
                "peak": ans.get("peak"), "video": ans["video"], "snapshot": {"t": ans["snapshot"]["t"]},
                "model": ans.get("model"), "live": live}
        (folder / META_NAME).write_text(json.dumps(meta), encoding="utf-8")
        logger.info(f"Live incident {det_id} created for {live['source']!r} ({label}, p={ans['binary']['p_anomalous']:.2f})")
        try:
            self.alert_hook(job_id, ans, det_id)
        except Exception:  # noqa: BLE001 -- an alert failure must not fail the tick
            logger.error(f"Alert hook failed for live incident {det_id}", exc_info=True)
        return det_id
