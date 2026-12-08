"""Phase 9.2: live endpoint, uploads-first busy policy, live threshold, incidents (H.264 clip), cooldown per camera,
[SIMULATED] alerts. Fake engine, temporary database and folders, alerts captured (never sent)."""
import io
import json
import sqlite3
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase7_api import FakeEngine, answer, client_factory  # noqa: E402,F401

from config import Config  # noqa: E402
from inference import live_config  # noqa: E402
from inference.live_frames import LiveInputError  # noqa: E402
from services.notification_service import alert_text  # noqa: E402
from services.v3_engine import LiveBusy  # noqa: E402

FAST_THR = 0.707


def jpeg(v):
    ok, b = cv2.imencode(".jpg", np.full((240, 320, 3), v, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return b.tobytes()


FRAMES = [jpeg(i * 7 % 256) for i in range(64)]
STAMPS = [1_700_000_000_000 + i * 125.0 for i in range(64)]          # 8 fps, 8 s


class LiveEngine(FakeEngine):
    """FakeEngine + analyze_live; ``p`` sets p_anomalous of the next ticks."""

    def __init__(self, p=0.9, busy=False, bad=False):
        super().__init__()
        self.p, self.busy, self.bad, self.live_calls = p, busy, bad, 0

    def analyze_live(self, blobs, stamps):
        if self.busy:
            raise LiveBusy("GPU busy")
        if self.bad:
            raise LiveInputError("frame 3 is not a readable JPEG")
        self.live_calls += 1
        a = answer("fast", p_anom=self.p, thr=FAST_THR)
        a["timeline"] = [{"segment": 13, "score": 1.0, "t_start": 3.25, "t_end": 3.75}]
        a["peak"] = a["timeline"][0]
        a["live"] = {"window_s": 8.0, "frames": len(blobs), "frame_size": [320, 240], "max_sampling_gap_s": 0.06,
                     "peak_frame": 27}
        a["timing_s"] = {"decode": 0.2, "features": 9.6, "head": 0.03, "total": 9.9}
        return a

    def status(self):
        return {"device": "cpu", "gpu_memory": None,
                "modes": {"fast": {"loaded": True, "binary_threshold": FAST_THR}, "accurate": {"loaded": False}}}


@pytest.fixture
def live(client_factory, tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "SNAPSHOT_DIR", str(tmp_path / "snap"))
    monkeypatch.setattr(live_config, "LIVE_THRESHOLD_FILE", tmp_path / "live_threshold.json")   # not fitted

    def make(engine=None):
        eng = engine or LiveEngine()
        client, app, alerts = client_factory(eng)
        return client, app, alerts, eng
    return make


def tick(client, source="WEBCAM-1", kind="webcam", frames=FRAMES, stamps=STAMPS):
    data = {"frames": [(io.BytesIO(b), f"f{i}.jpg") for i, b in enumerate(frames)],
            "timestamps": json.dumps(stamps), "source": source, "kind": kind}
    return client.post("/api/v3/live/analyze", data=data, content_type="multipart/form-data")


def db_rows(app, sql):
    with sqlite3.connect(Config.DB_PATH) as c:
        return c.execute(sql).fetchall()


# ------------------------------------------------------------------------------------------- basics
def test_not_available_without_a_live_engine(client_factory):
    client, _, _ = client_factory(FakeEngine())
    r = tick(client)
    assert r.status_code == 503


def test_not_flagged_tick_stores_nothing(live):
    client, app, alerts, eng = live(LiveEngine(p=0.5))
    r = tick(client)
    assert r.status_code == 200
    j = r.get_json()
    assert j["flagged"] is False and j["incident"] is None and j["incident_id"] is None
    assert j["threshold"] == FAST_THR and j["threshold_fitted"] is False
    assert "not yet fitted" in j["threshold_source"]
    assert j["frames"] == 64 and j["timing_s"]["total"] == 9.9
    assert db_rows(app, "SELECT COUNT(*) FROM detections")[0][0] == 0
    assert not list((Path(app.extensions["viodetect_v3"]["queue"].upload_dir)).iterdir())
    assert alerts == []


# ------------------------------------------------------------------------------------------- incidents
def test_flagged_tick_creates_one_incident_with_a_playable_h264_clip(live):
    import av
    client, app, alerts, eng = live()
    j = tick(client).get_json()
    assert j["flagged"] is True and j["incident"] == "created"
    det = j["incident_id"]
    (row,) = db_rows(app, f"SELECT filename, mode, primary_prediction, decision_tier FROM detections WHERE id = {det}")
    assert row == ("WEBCAM-1 · live", "fast", "Violent", "top3_only")
    (job_id,) = db_rows(app, f"SELECT id FROM analysis_jobs WHERE detection_id = {det} AND status = 'done'")[0]
    folder = Path(app.extensions["viodetect_v3"]["queue"].upload_dir) / job_id
    with av.open(str(folder / "clip.mp4")) as c:
        st = c.streams.video[0]
        assert st.codec_context.name == "h264" and (st.width, st.height) == (320, 240)
        assert sum(1 for _ in c.decode(st)) == 64
    assert (Path(Config.SNAPSHOT_DIR) / f"{job_id}.jpg").read_bytes() == FRAMES[27]       # the peak frame
    meta = json.loads((folder / "_job.json").read_text(encoding="utf-8"))
    assert meta["live"]["source"] == "WEBCAM-1" and meta["live"]["simulated"] is False
    assert meta["binary"]["threshold_fitted"] is False
    inc = client.get(f"/history/{det}").get_json()
    assert inc["video_url"] and inc["snapshot_url"] and inc["details"]["live"]["kind"] == "webcam"
    assert client.get(inc["video_url"]).status_code == 200
    assert len(alerts) == 1
    assert alerts[0]["source"] == "WEBCAM-1" and alerts[0]["simulated"] is False
    assert alerts[0]["detected_category"] == "Suspicious activity"


def test_one_incident_per_camera_per_cooldown(live):
    client, app, alerts, eng = live()
    svc = app.extensions["viodetect_v3"]["live"]
    clock = [1000.0]
    svc.clock = lambda: clock[0]
    assert tick(client).get_json()["incident"] == "created"
    clock[0] += 30
    second = tick(client).get_json()
    assert second["flagged"] is True and second["incident"] == "cooldown" and second["incident_id"] is None
    assert tick(client, source="CAM-2").get_json()["incident"] == "created"        # another camera
    clock[0] += 31                                                                   # 61 s after the first
    assert tick(client).get_json()["incident"] == "created"
    assert db_rows(app, "SELECT COUNT(*) FROM detections")[0][0] == 3
    assert [a["source"] for a in alerts] == ["WEBCAM-1", "CAM-2", "WEBCAM-1"]


def test_simulated_feed_is_marked_everywhere(live, tmp_path):
    from test_phase93_sim import make_data
    from services.sim_videos import SimVideos
    client, app, alerts, eng = live()
    app.extensions["viodetect_v3"]["sim"] = SimVideos(make_data(tmp_path))     # 9.3: sim ticks name a listed video
    data = {"frames": [(io.BytesIO(b), f"f{i}.jpg") for i, b in enumerate(FRAMES)], "timestamps": json.dumps(STAMPS),
            "source": "SIM-Robbery102", "kind": "sim", "sim_video_id": "test__Robbery102_x264"}
    j = client.post("/api/v3/live/analyze", data=data, content_type="multipart/form-data").get_json()
    assert j["simulated"] is True
    (fn,) = db_rows(app, f"SELECT filename FROM detections WHERE id = {j['incident_id']}")[0]
    assert fn == "SIM-Robbery102 · simulated"
    assert alerts[0]["simulated"] is True
    inc = client.get(f"/history/{j['incident_id']}").get_json()
    assert inc["details"]["live"]["simulated"] is True


def test_alert_text_says_simulated():
    base = {"label": "Suspicious activity", "confidence": 0.9, "mode": "fast", "basis": "binary", "threshold": 0.71,
            "peak": None, "filename": "SIM-1 · simulated", "timestamp": "2026-12-08 12:00"}
    t = alert_text({**base, "simulated": True})
    assert t["subject"].startswith("[SIMULATED] VioDetect alert")
    assert t["body"].startswith("[SIMULATED] VioDetect alert") and "not a real camera" in t["body"]
    assert "[SIMULATED]" in t["caption"]
    plain = alert_text(base)
    assert "[SIMULATED]" not in plain["subject"] + plain["body"] + plain["caption"]


def test_live_runs_stay_out_of_upload_timing(live):
    client, app, alerts, eng = live()
    tick(client)
    t = client.get("/api/v3/timing").get_json()
    assert t["fast"]["warm"]["n"] == 0 and t["fast"]["cold"]["n"] == 0


def test_delete_removes_clip_and_snapshot(live):
    client, app, alerts, eng = live()
    j = tick(client).get_json()
    (job_id,) = db_rows(app, f"SELECT id FROM analysis_jobs WHERE detection_id = {j['incident_id']}")[0]
    assert client.delete(f"/history/{j['incident_id']}").status_code == 200
    assert not (Path(app.extensions["viodetect_v3"]["queue"].upload_dir) / job_id).exists()
    assert not (Path(Config.SNAPSHOT_DIR) / f"{job_id}.jpg").exists()


# ------------------------------------------------------------------------------------------- threshold
def test_fitted_live_threshold_is_used(live, tmp_path):
    (tmp_path / "live_threshold.json").write_text(json.dumps({"threshold": 0.93, "fitted": True}), encoding="utf-8")
    client, app, alerts, eng = live(LiveEngine(p=0.9))                 # above fast 0.707, below live 0.93
    j = tick(client).get_json()
    assert j["threshold"] == 0.93 and j["threshold_fitted"] is True and j["flagged"] is False
    assert alerts == []


# ------------------------------------------------------------------------------------------- busy policy
def _job(app, status):
    with sqlite3.connect(Config.DB_PATH) as c:
        c.execute("INSERT INTO analysis_jobs (id, filename, mode, status, progress, created_at) "
                  "VALUES (?, 'up.mp4', 'accurate', ?, 0, '2026-12-08 12:00:00')", (f"job-{status}", status))


@pytest.mark.parametrize("status,reason", [("queued", "upload_waiting"), ("running", "upload_running")])
def test_uploads_first(live, status, reason):
    client, app, alerts, eng = live()
    _job(app, status)
    r = tick(client)
    assert r.status_code == 409 and r.get_json()["busy"] == reason
    assert eng.live_calls == 0                                           # refused before touching the GPU
    assert client.get("/api/v3/status").get_json()["live"]["busy"] == reason


def test_gpu_busy_is_409_not_queued(live):
    client, app, alerts, eng = live(LiveEngine(busy=True))
    r = tick(client)
    assert r.status_code == 409 and r.get_json()["busy"] == "gpu_busy"


@pytest.mark.parametrize("kw,msg", [
    ({"source": "../etc"}, "source"),
    ({"source": ""}, "source"),
    ({"kind": "rtsp"}, "kind"),
    ({"stamps": "not json"}, None),
])
def test_bad_requests_are_400(live, kw, msg):
    client, app, alerts, eng = live()
    if "stamps" in kw:
        data = {"frames": [(io.BytesIO(b), "f.jpg") for b in FRAMES], "timestamps": kw["stamps"],
                "source": "WEBCAM-1", "kind": "webcam"}
        r = client.post("/api/v3/live/analyze", data=data, content_type="multipart/form-data")
    else:
        r = tick(client, **kw)
    assert r.status_code == 400
    if msg:
        assert msg in r.get_json()["error"]


def test_engine_input_error_is_400(live):
    client, app, alerts, eng = live(LiveEngine(bad=True))
    r = tick(client)
    assert r.status_code == 400 and "readable JPEG" in r.get_json()["error"]


def test_status_reports_live_threshold_not_fitted(live):
    client, app, alerts, eng = live()
    lv = client.get("/api/v3/status").get_json()["live"]
    assert lv == {"busy": None, "threshold": FAST_THR, "threshold_fitted": False,
                  "threshold_source": "fast-mode threshold (whole videos); live threshold not yet fitted",
                  "mode": "fast", "cooldown_s": Config.ALERT_COOLDOWN_S}
