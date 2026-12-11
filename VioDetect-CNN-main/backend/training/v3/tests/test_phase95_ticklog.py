"""Phase 9.5: live tick log (JSONL, numbers and labels only), selection of the simulated-feed test videos."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase7_api import client_factory  # noqa: E402,F401
from test_phase92_live import FRAMES, STAMPS, LiveEngine, live, tick  # noqa: E402,F401

from config import Config  # noqa: E402


def _rows(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]


def test_tick_log_records_answered_busy_and_refused_ticks(live, tmp_path, monkeypatch):
    log = tmp_path / "ticks.jsonl"
    monkeypatch.setattr(Config, "LIVE_TICK_LOG", str(log))
    eng = LiveEngine(p=0.9)
    client, app, alerts, _ = live(eng)
    assert tick(client).status_code == 200
    eng.busy = True
    assert tick(client).status_code == 409
    eng.busy = False
    assert tick(client, source="bad/name").status_code == 400
    r = _rows(log)
    assert [x["status"] for x in r] == ["ok", "busy", "refused"]
    ok = r[0]
    assert ok["source"] == "WEBCAM-1" and ok["kind"] == "webcam" and ok["sim_video_id"] is None
    assert ok["p"] == 0.9 and ok["flagged"] is True and ok["incident"] == "created" and ok["incident_id"]
    assert ok["server_s"] == {"decode": 0.2, "features": 9.6, "head": 0.03, "total": 9.9}
    assert ok["capture_end_ms"] == STAMPS[-1] and ok["capture_start_ms"] == STAMPS[0]
    assert ok["capture_end_to_response_ms"] == round(ok["server_ms"] - STAMPS[-1], 1)
    assert r[1]["busy"] == "gpu_busy" and "p" not in r[1]
    assert "source" in r[2]["error"]
    text = log.read_text(encoding="utf-8")
    assert len(text) < 3000 and "\\xff\\xd8" not in text                 # numbers and labels only, no frames


def test_tick_log_off_by_default(live, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "LIVE_TICK_LOG", "")
    client, app, alerts, _ = live(LiveEngine(p=0.1))
    assert tick(client).status_code == 200
    assert not list(tmp_path.glob("*.jsonl"))


def test_simulated_feed_selection_is_fixed_and_documented():
    from inference.live_e2e import SELECTION_SEED, select_sim_videos
    rows = [{"id": f"n{i}", "class": "NormalVideos", "duration_s": 60 + i} for i in range(10)] + \
           [{"id": f"a{i}", "class": c, "duration_s": 90.0} for i, c in enumerate(["Arson", "Arson", "Robbery", "Fighting", "Stealing"])] + \
           [{"id": "long", "class": "Shooting", "duration_s": 400.0}, {"id": "short", "class": "Abuse", "duration_s": 30.0}]
    a = select_sim_videos(rows)
    assert a == select_sim_videos(list(reversed(rows)))                    # order of the list does not matter
    assert [v["class"] for v in a["normal"]] == ["NormalVideos"] * 3
    assert len(a["anomalous"]) == 3 and len({v["class"] for v in a["anomalous"]}) == 3   # 3 different classes
    assert all(60 <= v["duration_s"] <= 180 for v in a["normal"] + a["anomalous"])
    assert SELECTION_SEED == 95


def test_analysis_latency_false_alarms_per_scene_and_caught():
    from inference.live_e2e import analyse
    sel = {"normal": [{"id": "n1", "class": "NormalVideos"}, {"id": "n2", "class": "NormalVideos"}],
           "anomalous": [{"id": "a1", "class": "Robbery"}, {"id": "a2", "class": "Arson"}]}

    def row(kind, vid, flagged, end, p=0.5, lat=11000.0, srv=10.0):
        return {"status": "ok", "kind": kind, "sim_video_id": vid, "flagged": flagged, "p": p,
                "capture_start_ms": end - 16000, "capture_end_ms": end, "capture_end_to_response_ms": lat,
                "server_s": {"total": srv, "features": srv - 0.4}, "incident": "created" if flagged else None}
    rows = ([row("webcam", None, i == 3, 1000 + i * 15000) for i in range(20)]
            + [row("sim", "n1", False, 1000 + i * 15000) for i in range(5)]
            + [row("sim", "n2", True, 1000 + i * 15000, lat=13000, srv=12) for i in range(4)]
            + [row("sim", "a1", i >= 2, 50000 + i * 15000, p=0.9) for i in range(5)]
            + [row("sim", "a2", False, 90000 + i * 15000) for i in range(3)]
            + [{"status": "busy", "busy": "upload_running"}, {"status": "refused", "error": "x"}])
    r = analyse(rows, sel)
    assert (r["ticks_answered"], r["ticks_busy"], r["ticks_refused"]) == (37, 1, 1)
    assert r["latency_s"]["capture_end_to_response"] == {"n": 37, "median": 11.0, "min": 11.0, "max": 13.0}
    fa = r["false_alarms"]
    assert fa["pooled"] == {"ticks": 29, "flagged": 5, "per_tick": round(5 / 29, 3)}
    assert fa["per_scene"]["webcam"]["flagged"] == 1 and fa["per_scene"]["n1"]["flagged"] == 0
    assert fa["per_scene"]["n2"]["per_tick"] == 1.0
    a1, a2 = r["anomalous_videos"]["a1"], r["anomalous_videos"]["a2"]
    assert a1["caught"] and a1["first_flagged_tick"] == 3 and a1["first_flagged_window_end_s"] == 46.0
    assert not a2["caught"] and a2["first_flagged_tick"] is None
