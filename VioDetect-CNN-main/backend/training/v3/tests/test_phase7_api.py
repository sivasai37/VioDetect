"""Phase 7.5: the Flask API with a fake engine (no GPU, tmp database, no real alerts)."""
import io
import sqlite3
import sys
import time
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from config import Config  # noqa: E402
from services import notification_service  # noqa: E402
from services.v3_engine import alert_for, legacy_block  # noqa: E402


def answer(mode="fast", tier=None, label=None, conf=0.9, p_anom=0.97, thr=0.71, top1="Robbery"):
    tier = tier or ("top3_only" if mode == "fast" else "class")
    a = {"mode": mode, "model": {"name": f"app_{mode}", "bundle_commit": "abcdef1234"},
         "decision": {"tier": tier, "label": label, "confidence": conf},
         "top3": [{"class": top1, "p": 0.6}, {"class": "Burglary", "p": 0.2}, {"class": "Stealing", "p": 0.1}],
         "groups": {"Theft": 0.9}, "binary": {"p_anomalous": p_anom, "violent": p_anom >= thr, "threshold": thr},
         "timeline": [{"segment": 1, "score": 0.8, "t_start": 0.0, "t_end": 2.0}],
         "video": {"duration_s": 10.0, "fps": 30.0, "frames": 300}, "timing_s": {"total": 0.1}}
    a["legacy"] = legacy_block(a)
    return a


class FakeEngine:
    def __init__(self, fail=False):
        self.fail, self.calls = fail, []

    def process(self, path, mode, progress):
        self.calls.append((Path(path).name, mode, Path(path).read_bytes()))
        progress("features", 0.5)
        if self.fail:
            raise ValueError("Could not read this video file (fake)")
        return answer(mode, label=None if mode == "fast" else "Robbery")

    def status(self):
        return {"device": "cpu", "gpu_memory": None, "modes": {"fast": {"loaded": True}, "accurate": {"loaded": False}}}


@pytest.fixture
def client_factory(tmp_path, monkeypatch):
    db = tmp_path / "database.db"
    monkeypatch.setattr(Config, "DB_PATH", str(db))
    alerts = []
    monkeypatch.setattr(notification_service.NotificationService, "trigger_alerts",
                        classmethod(lambda cls, **kw: alerts.append(kw)))
    from app import create_app
    made = []

    def make(engine=None):
        app = create_app(engine=engine or FakeEngine(), upload_dir=str(tmp_path / "up"))
        app.testing = True
        made.append(app)
        return app.test_client(), app, alerts

    yield make
    for app in made:
        app.extensions["viodetect_v3"]["queue"].stop()


def upload(name="clip.mp4", data=b"fake video", **form):
    return {"file": (io.BytesIO(data), name), **form}


def poll(client, job_id, timeout=10):
    t = time.time()
    while time.time() - t < timeout:
        j = client.get(f"/api/v3/jobs/{job_id}").get_json()
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise TimeoutError


def test_no_tensorflow_in_request_path(client_factory):
    client_factory()
    assert "tensorflow" not in sys.modules


def test_predict_fast_mode_old_format_plus_v3(client_factory):
    c, app, alerts = client_factory()
    r = c.post("/predict", data=upload(), content_type="multipart/form-data")
    assert r.status_code == 200
    j = r.get_json()
    assert j["Primary Prediction"] == "Violent" and j["Detected Category"] == "Suspicious activity"
    assert j["Confidence Score"] == 0.97 and j["v3"]["mode"] == "fast" and j["job_id"]
    hist = c.get("/history").get_json()
    row = hist[0] if isinstance(hist, list) else hist["history"][0]
    assert row["mode"] == "fast" and row["decision_tier"] == "top3_only" and row["detected_category"] == "Robbery"
    assert alerts and alerts[0]["detected_category"] == "Suspicious activity"
    assert alerts[0]["respect_settings_threshold"] is False
    assert c.get("/analytics").get_json()["byMode"] == {"fast": 1}


def test_analyze_accurate_job_lifecycle(client_factory):
    c, app, alerts = client_factory()
    r = c.post("/api/v3/analyze", data=upload(mode="accurate"), content_type="multipart/form-data")
    assert r.status_code == 202
    jid = r.get_json()["job_id"]
    j = poll(c, jid)
    assert j["status"] == "done" and j["result"]["decision"]["label"] == "Robbery"
    assert j["result"]["legacy"] == {"Primary Prediction": "Violent", "Detected Category": "Robbery",
                                     "Confidence Score": 0.9}
    assert c.get("/api/v3/jobs/nope").status_code == 404
    assert c.get("/api/v3/models").get_json()["upload"]["max_mb"] == 500


def test_upload_validation(client_factory):
    c, app, _ = client_factory()
    assert c.post("/predict", data={}, content_type="multipart/form-data").status_code == 400
    r = c.post("/predict", data=upload("notes.txt"), content_type="multipart/form-data")
    assert r.status_code == 415 and ".mp4" in r.get_json()["allowed"]
    r = c.post("/api/v3/analyze", data=upload(mode="turbo"), content_type="multipart/form-data")
    assert r.status_code == 400
    assert app.config["MAX_CONTENT_LENGTH"] == 500 * 1024 * 1024
    app.config["MAX_CONTENT_LENGTH"] = 1024                              # simulate the limit with a small file
    r = c.post("/predict", data=upload(data=b"x" * 4096), content_type="multipart/form-data")
    assert r.status_code == 413 and "500 MB" in r.get_json()["error"]


def test_predict_frame_is_503_json(client_factory):
    c, _, _ = client_factory()
    r = c.post("/predict-frame", json={"image": "data:image/jpeg;base64,AAAA"})
    assert r.status_code == 503 and r.get_json()["error"] == "Live mode is being upgraded"


def test_unreadable_video_is_400(client_factory):
    c, _, _ = client_factory()
    eng = FakeEngine(fail=True)
    c, _, _ = client_factory(eng)
    r = c.post("/predict", data=upload(), content_type="multipart/form-data")
    assert r.status_code == 400 and "Could not read" in r.get_json()["error"]


def test_old_rows_still_listed_after_migration(client_factory, tmp_path):
    c, app, _ = client_factory()
    with sqlite3.connect(Config.DB_PATH) as conn:
        conn.execute("INSERT INTO detections (filename, primary_prediction, detected_category, confidence_score) "
                     "VALUES ('old.mp4', 'Violent', 'Fighting', 0.8)")
    hist = c.get("/history").get_json()
    rows = hist if isinstance(hist, list) else hist["history"]
    old = [r for r in rows if r["filename"] == "old.mp4"][0]
    assert old["mode"] is None and old["detected_category"] == "Fighting"


@pytest.mark.parametrize("a, expected", [
    (answer("fast", p_anom=0.97), "Suspicious activity"),
    (answer("fast", p_anom=0.50), None),
    (answer("accurate", tier="class", label="Robbery"), "Robbery"),
    (answer("accurate", tier="group", label="Violence"), "Violence"),
    (answer("accurate", tier="class", label="NormalVideos", p_anom=0.1), None),
    # changed 2026-12-06 (8.3/8.4): every CRITICAL video alerts; not flagged and not named -> no alert
    (answer("accurate", tier="uncertain", label=None, p_anom=0.99), "Suspicious activity (most likely Robbery, 60%)"),
    (answer("accurate", tier="uncertain", label=None, p_anom=0.30), None),
    (answer("accurate", tier="class", label="NormalVideos", p_anom=0.99, top1="NormalVideos"),
     "Suspicious activity (most likely Normal, 60%)"),
])
def test_alert_rules(a, expected):
    got = alert_for(a)
    assert (got["category"] if got else None) == expected


def test_legacy_block_rules():
    assert legacy_block(answer("fast", p_anom=0.3)) == {"Primary Prediction": "Non-Violent",
                                                         "Detected Category": "NormalVideos", "Confidence Score": 0.7}
    un = legacy_block(answer("accurate", tier="uncertain", label=None, p_anom=0.99))
    assert un == {"Primary Prediction": "Violent", "Detected Category": "Uncertain", "Confidence Score": 0.6}
    # a confident crime class counts as Violent even if p_anomalous sits just under the binary threshold
    assert legacy_block(answer("accurate", tier="class", label="Robbery", p_anom=0.70))["Primary Prediction"] == "Violent"
