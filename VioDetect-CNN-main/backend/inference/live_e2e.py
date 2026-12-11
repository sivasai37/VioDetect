r"""
live_e2e.py  (Phase 9.5)
========================
The real end-to-end check of the live camera: which test videos the simulated feed plays, and the analysis of the
tick log (``VIODETECT_LIVE_TICK_LOG``, written by ``services/live_service.py``).

**Selection (fixed before running, seed 95):** from the Anomaly_Test videos on this PC (``services/sim_videos``),
length 60-180 s: 3 normal videos, and 3 anomalous videos from 3 different classes (classes drawn first, then one
video per class). The rows are sorted by id first, so the result does not depend on the listing order.

**Analysis:** answered ticks only (busy / refused ticks are counted separately):
* latency: capture end -> response (browser clock = server clock on this machine) and server analysis, median/min/max;
* false alarms per tick, pooled (webcam + normal test videos) and per scene (the webcam, each normal video);
* each anomalous video: caught (>= 1 flagged tick), the first flagged tick and its time into the playback.

    venv-v3\Scripts\python -m inference.live_e2e select --out training\v3\logs\p95_selection.json
    venv-v3\Scripts\python -m inference.live_e2e analyse --log training\v3\logs\p95_ticks.jsonl \
        --selection training\v3\logs\p95_selection.json --out training\v3\logs\p95_result.json
"""

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

SELECTION_SEED = 95
MIN_S, MAX_S = 60.0, 180.0
NORMAL = "NormalVideos"


def select_sim_videos(rows: Sequence[dict], seed: int = SELECTION_SEED, n: int = 3) -> Dict[str, List[dict]]:
    ok = sorted((r for r in rows if r.get("duration_s") is not None and MIN_S <= float(r["duration_s"]) <= MAX_S),
                key=lambda r: r["id"])
    rng = np.random.default_rng(seed)
    normal = [r for r in ok if r["class"] == NORMAL]
    anom = [r for r in ok if r["class"] != NORMAL]
    pick_n = [normal[i] for i in sorted(rng.choice(len(normal), n, replace=False))]
    classes = sorted({r["class"] for r in anom})
    pick_c = [classes[i] for i in sorted(rng.choice(len(classes), n, replace=False))]
    pick_a = []
    for c in pick_c:
        vs = [r for r in anom if r["class"] == c]
        pick_a.append(vs[int(rng.integers(len(vs)))])
    keep = ("id", "class", "name", "duration_s")
    return {"normal": [{k: r.get(k) for k in keep} for r in pick_n],
            "anomalous": [{k: r.get(k) for k in keep} for r in pick_a]}


def _stats(v: List[float]) -> Optional[dict]:
    if not v:
        return None
    return {"n": len(v), "median": round(statistics.median(v), 2), "min": round(min(v), 2), "max": round(max(v), 2)}


def _rate(rows: List[dict]) -> dict:
    f = sum(bool(r["flagged"]) for r in rows)
    return {"ticks": len(rows), "flagged": f, "per_tick": round(f / len(rows), 3) if rows else None}


def analyse(rows: Sequence[dict], selection: dict) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]
    out = {"ticks_answered": len(ok),
           "ticks_busy": sum(r.get("status") == "busy" for r in rows),
           "ticks_refused": sum(r.get("status") == "refused" for r in rows),
           "incidents_created": sum(r.get("incident") == "created" for r in ok)}
    out["latency_s"] = {
        "capture_end_to_response": _stats([r["capture_end_to_response_ms"] / 1000 for r in ok
                                           if r.get("capture_end_to_response_ms") is not None]),
        "server_total": _stats([r["server_s"]["total"] for r in ok if (r.get("server_s") or {}).get("total") is not None]),
        "server_features": _stats([r["server_s"]["features"] for r in ok if (r.get("server_s") or {}).get("features") is not None]),
    }
    webcam = [r for r in ok if r.get("kind") == "webcam"]
    scenes = {"webcam": _rate(webcam)} if webcam else {}
    normal_ids = [v["id"] for v in selection["normal"]]
    for vid in normal_ids:
        scenes[vid] = _rate([r for r in ok if r.get("kind") == "sim" and r.get("sim_video_id") == vid])
    pooled = webcam + [r for r in ok if r.get("kind") == "sim" and r.get("sim_video_id") in normal_ids]
    out["false_alarms"] = {"pooled": _rate(pooled), "per_scene": scenes,
                           "per_hour_at_15s_pooled": round(_rate(pooled)["per_tick"] * 240, 1) if pooled else None}
    caught = {}
    for v in selection["anomalous"]:
        ticks = sorted((r for r in ok if r.get("kind") == "sim" and r.get("sim_video_id") == v["id"]),
                       key=lambda r: r["capture_end_ms"])
        first = next((i for i, r in enumerate(ticks) if r["flagged"]), None)
        t0 = ticks[0]["capture_start_ms"] if ticks else None
        caught[v["id"]] = {
            "class": v["class"], "ticks": len(ticks), "flagged_ticks": sum(bool(r["flagged"]) for r in ticks),
            "caught": first is not None, "first_flagged_tick": None if first is None else first + 1,
            "first_flagged_window_end_s": None if first is None else round((ticks[first]["capture_end_ms"] - t0) / 1000, 1),
            "p_per_tick": [round(r["p"], 3) for r in ticks]}
    out["anomalous_videos"] = caught
    out["other_sim_videos"] = sorted({r.get("sim_video_id") for r in ok if r.get("kind") == "sim"}
                                     - set(normal_ids) - {v["id"] for v in selection["anomalous"]})
    for vid in normal_ids:
        out["false_alarms"]["per_scene"][vid]["p_per_tick"] = [
            round(r["p"], 3) for r in sorted((r for r in ok if r.get("sim_video_id") == vid), key=lambda r: r["capture_end_ms"])]
    if webcam:
        out["false_alarms"]["per_scene"]["webcam"]["p_per_tick"] = [round(r["p"], 3) for r in webcam]
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--out", required=True)
    a_ = sub.add_parser("analyse")
    a_.add_argument("--log", required=True)
    a_.add_argument("--selection", required=True)
    a_.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "select":
        from services.sim_videos import SIM_VIDEOS
        sel = {"seed": SELECTION_SEED, "rule": f"Anomaly_Test videos on this PC, {MIN_S:g}-{MAX_S:g} s; 3 normal; "
                                               "3 anomalous from 3 different classes (classes first, then one video each)",
               **select_sim_videos(SIM_VIDEOS.list())}
        Path(a.out).write_text(json.dumps(sel, indent=1), encoding="utf-8")
        print(json.dumps(sel, indent=1))
    else:
        rows = [json.loads(l) for l in Path(a.log).read_text(encoding="utf-8").splitlines() if l.strip()]
        res = analyse(rows, json.loads(Path(a.selection).read_text(encoding="utf-8")))
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
