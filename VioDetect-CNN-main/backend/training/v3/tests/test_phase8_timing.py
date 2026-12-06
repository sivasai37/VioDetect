"""Phase 8.2: measured time per mode, computed from the records (warm median; cold and unknown apart)."""
import json
import sqlite3
import statistics
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase7_api import answer, client_factory, poll, upload  # noqa: E402,F401
from test_phase8_api import SnapEngine, analysed  # noqa: E402

from config import Config  # noqa: E402
from services.timing_service import WARMUP_FIX_UTC, classify  # noqa: E402

COPIES = [Path(r"D:\kiran\.tmp") / d / "database.db" for d in ("p75_real", "p76_e2e", "p8_telegram")]


class TimedEngine(SnapEngine):
    """Accurate pays the model load on its first job only, like the real engine."""

    def __init__(self):
        super().__init__()
        self.loaded = {"fast"}

    def process(self, path, mode, progress):
        a = super().process(path, mode, progress)
        cold = mode not in self.loaded
        self.loaded.add(mode)
        a["timing_s"] = {"total": 0.1, "model_loaded_in_job": cold, "model_load": 100.0 if cold else 0.0}
        return a


def test_classify_rules():
    assert classify("fast", "2026-12-06 13:52:25", None) == "cold"          # the 47.8 s run, before the fix
    assert classify("fast", "2026-12-06 13:59:18", None) == "warm"
    assert classify("accurate", "2026-12-06 13:58:43", None) == "unknown"  # load not recorded before 8.2
    assert classify("accurate", "2026-12-07 10:00:00", {"model_loaded_in_job": True}) == "cold"
    assert classify("accurate", "2026-12-07 10:00:00", {"model_loaded_in_job": False}) == "warm"
    assert classify("fast", "2026-12-01 00:00:00", {"model_loaded_in_job": False}) == "warm"  # record wins


@pytest.mark.skipif(not all(p.exists() for p in COPIES), reason="Phase 7 database copies not on this machine")
def test_real_runs_give_the_corrected_fast_median():
    """The mockup's 15.3 s was wrong: excluding the pre-warm-up run, the 3 fast runs give 14.704 s."""
    runs = []
    for p in COPIES:
        with sqlite3.connect(f"file:{p}?mode=ro", uri=True) as c:
            runs += c.execute("SELECT mode, timestamp, processing_s FROM detections WHERE mode IS NOT NULL").fetchall()
    fast = sorted(s for m, t, s in runs if m == "fast")
    assert fast == [11.255, 14.704, 15.774, 47.825]
    warm = [s for m, t, s in runs if m == "fast" and classify(m, t, None) == "warm"]
    assert sorted(warm) == [11.255, 14.704, 15.774] and statistics.median(warm) == 14.704
    assert [classify(m, t, None) for m, t, s in runs if m == "accurate"] == ["unknown", "unknown"]


def test_timing_endpoint_and_job_record(client_factory):
    c, app, _ = client_factory(TimedEngine())
    analysed(c, "a.mp4", mode="fast")
    first = analysed(c, "b.mp4", mode="accurate")     # loads the model
    analysed(c, "c.mp4", mode="accurate")             # warm
    q = app.extensions["viodetect_v3"]["queue"]
    meta = json.loads((q.upload_dir / first["id"] / "_job.json").read_text(encoding="utf-8"))
    assert meta["model_loaded_in_job"] is True and meta["mode"] == "accurate" and meta["processing_s"] >= 0
    # the record is not mistaken for the video, and is deleted with it
    assert c.get(f"/history/{first['detection_id']}/video").status_code == 200
    with sqlite3.connect(Config.DB_PATH) as db:          # older rows without a record
        db.execute("INSERT INTO detections (filename, primary_prediction, detected_category, confidence_score, "
                   "timestamp, mode, processing_s) VALUES ('old.mp4','Violent','Robbery',0.9,'2026-12-06 13:52:25',"
                   "'fast',47.825)")
        db.execute("INSERT INTO detections (filename, primary_prediction, detected_category, confidence_score, "
                   "timestamp, mode, processing_s) VALUES ('old2.mp4','Violent','Robbery',0.9,'2026-12-06 13:58:43',"
                   "'accurate',207.197)")
    t = c.get("/api/v3/timing").get_json()
    assert t["fast"]["warm"]["n"] == 1 and t["fast"]["cold"] == {"n": 1, "median_s": 47.825, "min_s": 47.825,
                                                                  "max_s": 47.825}
    assert t["accurate"]["warm"]["n"] == 1 and t["accurate"]["cold"]["n"] == 1 and t["accurate"]["unknown"]["n"] == 1
    assert t["warmup_fix_utc"] == WARMUP_FIX_UTC.replace(" ", "T") + "Z"
    c.delete(f"/history/{first['detection_id']}")
    assert not (q.upload_dir / first["id"]).exists()
    assert c.get("/api/v3/timing").get_json()["accurate"]["cold"]["n"] == 0


def test_timing_empty_database(client_factory):
    c, _, _ = client_factory(TimedEngine())
    t = c.get("/api/v3/timing").get_json()
    assert t["fast"]["warm"] == {"n": 0, "median_s": None, "min_s": None, "max_s": None}
