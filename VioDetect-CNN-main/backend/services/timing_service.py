"""
timing_service.py  (Phase 8.2)
==============================
Measured analysis times per mode, computed from the stored records (never typed by hand), for the Analyze
Footage cards and later the Operations Dashboard.

A run's ``processing_s`` is the real server time of that job. Runs are split so a typical time is not skewed:

* **warm**: the model was already loaded and warmed up -> the median shown as "typical time";
* **cold**: the job also paid a one-off cost -> shown separately, never in the median:
  - the model was loaded during the job (``_job.json`` next to the kept upload, written since 8.2;
    accurate mode loads on first use);
  - fast runs before the warm-up fix (docs/v3_phase7_backend.md 7.5: "the first fast job took 47.8 s, with
    44 s spent in features; after the fix it took 11.3 s"). Cut-off = WARMUP_FIX_UTC.
* **unknown**: accurate runs from before 8.2 without ``_job.json``: whether they loaded the model was not
  recorded, so they are counted but left out of both.

Fast runs after the warm-up fix without ``_job.json`` are warm: fast mode is loaded and warmed at server start.
"""

import json
import statistics
from typing import Any, Dict, List, Optional

from database.database import get_db_connection
from services.incident_service import INCIDENT_QUERY, IncidentFiles

# detections.timestamp is UTC. The warm-up pass went in between the 47.8 s run (13:52:25 UTC) and the 11.3 s
# run (job started 13:59:06 UTC) on 2026-12-06; committed in de5d18e.
WARMUP_FIX_UTC = "2026-12-06 13:55:00"
MODES = ("fast", "accurate")


def classify(mode: str, timestamp_utc: str, meta: Optional[Dict[str, Any]]) -> str:
    if meta is not None:
        return "cold" if meta.get("model_loaded_in_job") else "warm"
    if mode == "fast":
        return "warm" if timestamp_utc >= WARMUP_FIX_UTC else "cold"
    return "unknown"


def read_meta(files: IncidentFiles, job_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if not job_id:
        return None
    p = files.upload_dir / job_id / "_job.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, ValueError):
        return None


def _summary(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"n": 0, "median_s": None, "min_s": None, "max_s": None}
    return {"n": len(values), "median_s": round(statistics.median(values), 3),
            "min_s": round(min(values), 3), "max_s": round(max(values), 3)}


def timing_stats(files: IncidentFiles) -> Dict[str, Any]:
    with get_db_connection(files.db_path) as conn:
        rows = [dict(r) for r in conn.execute(INCIDENT_QUERY + " WHERE d.mode IS NOT NULL "
                                                               "AND d.processing_s IS NOT NULL")]
    groups: Dict[str, Dict[str, List[float]]] = {m: {"warm": [], "cold": [], "unknown": []} for m in MODES}
    for r in rows:
        if r["mode"] not in groups:
            continue
        kind = classify(r["mode"], r["timestamp"] or "", read_meta(files, r.get("job_id")))
        groups[r["mode"]][kind].append(float(r["processing_s"]))
    return {m: {"warm": _summary(g["warm"]), "cold": _summary(g["cold"]), "unknown": {"n": len(g["unknown"])}}
            for m, g in groups.items()} | {"warmup_fix_utc": WARMUP_FIX_UTC.replace(" ", "T") + "Z"}
