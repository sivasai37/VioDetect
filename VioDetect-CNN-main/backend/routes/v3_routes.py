"""
v3_routes.py  (Phase 7.5)
=========================
/api/v3/analyze   POST  multipart ``file`` (+ ``mode`` = fast | accurate)  -> 202 {job_id, ...}
/api/v3/jobs/<id> GET   status / stage / progress / result
/api/v3/models    GET   which modes are loaded, their models, thresholds and GPU memory
/api/v3/status    GET   console status bar: models, GPU, queue counts, alert channels as yes/no (8.1)
/api/v3/jobs      GET   recent jobs, newest first (8.1)
/api/v3/timing    GET   measured time per mode from the records: warm median, cold runs apart (8.2)

Upload rules (shared with /predict): allowed video extensions only; size limit ``Config.MAX_UPLOAD_MB`` is
enforced by Flask (``MAX_CONTENT_LENGTH`` -> 413 JSON, see app.py).
"""

import copy
import os
from typing import Optional, Tuple

from flask import Blueprint, Response, current_app, jsonify, request, send_file, url_for
from werkzeug.utils import secure_filename

from config import Config

v3_bp = Blueprint("v3_bp", __name__, url_prefix="/api/v3")

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpg", ".mpeg", ".wmv"}


def v3() -> dict:
    return current_app.extensions["viodetect_v3"]


def validate_upload() -> Tuple[Optional[object], Optional[str], Optional[Tuple[Response, int]]]:
    """-> (file, safe filename, None) or (None, None, (error response, status))."""
    if "file" not in request.files:
        return None, None, (jsonify({"error": "No file part"}), 400)
    f = request.files["file"]
    if not f.filename:
        return None, None, (jsonify({"error": "No selected file"}), 400)
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        return None, None, (jsonify({"error": f"Unsupported file type '{ext or '(none)'}'",
                                     "allowed": sorted(ALLOWED_EXTENSIONS)}), 415)
    name = secure_filename(f.filename)
    if not name or os.path.splitext(name)[1].lower() != ext:
        name = f"upload{ext}"
    return f, name, None


def public_result(result: dict, job_id: str) -> dict:
    """The answer as sent to clients: no local file paths; snapshot URL also after a restart."""
    if result is None:
        return None
    r = copy.deepcopy(result)
    snap = r.get("snapshot") or {}
    snap.pop("path", None)
    if v3()["queue"].snapshot_path(job_id) is not None:
        snap["url"] = url_for("v3_bp.snapshot", job_id=job_id)
    if snap:
        r["snapshot"] = snap
    return r


def job_payload(job: dict) -> dict:
    out = {k: job.get(k) for k in ("id", "filename", "mode", "status", "stage", "progress", "error",
                                    "detection_id", "created_at", "started_at", "finished_at", "position_in_queue")}
    if job.get("status") == "done":
        out["result"] = public_result(job.get("result"), job["id"])
    return out


@v3_bp.route("/analyze", methods=["POST"])
def analyze():
    f, name, err = validate_upload()
    if err:
        return err
    mode = (request.form.get("mode") or "fast").lower()
    if mode not in ("fast", "accurate"):
        return jsonify({"error": "mode must be 'fast' or 'accurate'"}), 400
    job_id = v3()["queue"].submit(f.save, name, mode)
    job = v3()["queue"].get(job_id)
    return jsonify({"job_id": job_id, "status": job["status"], "mode": mode,
                    "position_in_queue": job["position_in_queue"],
                    "poll": url_for("v3_bp.job", job_id=job_id)}), 202


@v3_bp.route("/jobs/<job_id>", methods=["GET"])
def job(job_id: str):
    j = v3()["queue"].get(job_id)
    if j is None:
        return jsonify({"error": "Unknown job id"}), 404
    return jsonify(job_payload(j))


@v3_bp.route("/jobs/<job_id>/snapshot", methods=["GET"])
def snapshot(job_id: str):
    p = v3()["queue"].snapshot_path(job_id)
    if p is None:
        return jsonify({"error": "No snapshot for this job"}), 404
    return send_file(p, mimetype="image/jpeg")


@v3_bp.route("/models", methods=["GET"])
def models():
    st = v3()["engine"].status()
    st["upload"] = {"max_mb": Config.MAX_UPLOAD_MB, "allowed_extensions": sorted(ALLOWED_EXTENSIONS)}
    st["expected_seconds_per_video_mx450"] = {"fast": 13, "accurate": 94}     # measured, Phase 7.2 (median)
    return jsonify(st)


# ------------------------------------------------------------------ Phase 8.1: console status bar + queue box
def channel_status() -> dict:
    """Alert channels as yes/no only: never a token, password, address or chat id."""
    from database.database import get_db_connection
    with get_db_connection(v3()["queue"].db_path) as conn:
        s = conn.execute("SELECT email_enabled, telegram_enabled, browser_enabled, confidence_threshold, "
                         "email_receiver, telegram_chat_id FROM settings WHERE id = 1").fetchone()
    s = dict(s) if s else {}
    server_on = bool(Config.ALERTS_ENABLED)

    def chan(enabled, dest, creds, missing):
        return {"enabled": bool(enabled), "destination_set": bool(dest), "credentials_set": bool(creds),
                "missing_env": [] if creds else missing,
                "will_send": bool(server_on and enabled and dest and creds)}

    return {
        "server_alerts_enabled": server_on,           # VIODETECT_ALERTS
        "cooldown_s": Config.ALERT_COOLDOWN_S,
        "settings_threshold": s.get("confidence_threshold"),
        "channels": {
            "telegram": chan(s.get("telegram_enabled"), s.get("telegram_chat_id"), Config.TELEGRAM_BOT_TOKEN,
                             ["TELEGRAM_BOT_TOKEN"]),
            "email": chan(s.get("email_enabled"), s.get("email_receiver"),
                          Config.SMTP_USERNAME and Config.SMTP_PASSWORD,
                          [k for k in ("SMTP_USERNAME", "SMTP_PASSWORD") if not getattr(Config, k)]),
            "browser": {"enabled": bool(s.get("browser_enabled"))},
        },
    }


@v3_bp.route("/status", methods=["GET"])
def status():
    import time as _time
    st = v3()["engine"].status()
    gpu = st.get("gpu_memory") or {}
    return jsonify({
        "online": True,
        "server_time_utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime()),
        "device": st.get("device"),
        # used_mb = whole card (CUDA runtime + libraries + models); models_mb = torch allocations only (8.5)
        "gpu": ({"used_mb": gpu.get("device_used_mb"), "total_mb": gpu.get("device_total_mb"),
                 "models_mb": gpu.get("allocated_mb")} if gpu else None),
        "modes": st.get("modes", {}),
        "queue": v3()["queue"].counts(),
        "alerts": channel_status(),
        "upload": {"max_mb": Config.MAX_UPLOAD_MB, "allowed_extensions": sorted(ALLOWED_EXTENSIONS)},
    })


@v3_bp.route("/jobs", methods=["GET"])
def jobs():
    try:
        limit = max(1, min(int(request.args.get("limit", 20)), 200))
    except ValueError:
        return jsonify({"error": "limit must be an integer"}), 400
    return jsonify(v3()["queue"].recent(limit))


@v3_bp.route("/timing", methods=["GET"])
def timing():
    """Measured time per mode from the stored records: warm median, cold runs apart (Phase 8.2)."""
    from services.incident_service import IncidentFiles
    from services.timing_service import timing_stats
    q = v3()["queue"]
    return jsonify(timing_stats(IncidentFiles(q.upload_dir, q.snapshot_dir, q.db_path)))
