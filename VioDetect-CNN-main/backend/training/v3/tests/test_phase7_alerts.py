"""Phase 7.5b: alert content, snapshot attachment, cooldown per source -- with fake senders (nothing is sent)."""
import email
import io
import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from config import Config  # noqa: E402
from database.database import init_db  # noqa: E402
from services.notification_service import NotificationService, alert_text  # noqa: E402

JPEG = b"\xff\xd8\xff\xe0fake-jpeg-bytes\xff\xd9"


class FakeSMTP:
    sent = []

    def __init__(self, host, port, timeout=None):
        self.host, self.port = host, port

    def starttls(self):
        pass

    def login(self, user, password):
        self.user = user

    def sendmail(self, frm, to, msg):
        FakeSMTP.sent.append({"from": frm, "to": to, "msg": msg})

    def quit(self):
        pass


class FakeHTTP:
    sent = []

    def __init__(self, req, timeout=None):
        FakeHTTP.sent.append({"url": req.full_url, "data": req.data, "headers": dict(req.headers)})

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def read(self):
        return json.dumps({"ok": True}).encode()


@pytest.fixture
def env(tmp_path, monkeypatch):
    db = tmp_path / "database.db"
    monkeypatch.setattr(Config, "DB_PATH", str(db))
    init_db(str(db))
    with sqlite3.connect(db) as c:
        c.execute("UPDATE settings SET email_enabled=1, telegram_enabled=1, confidence_threshold=0.6, "
                  "email_receiver='receiver@example.org', telegram_chat_id='12345' WHERE id=1")
    monkeypatch.setattr(Config, "SMTP_USERNAME", "sender@example.org")
    monkeypatch.setattr(Config, "SMTP_PASSWORD", "not-a-real-password")
    monkeypatch.setattr(Config, "TELEGRAM_BOT_TOKEN", "000:FAKE")
    monkeypatch.setattr(Config, "ALERT_COOLDOWN_S", 60.0)
    monkeypatch.setattr(NotificationService, "smtp_factory", FakeSMTP)
    monkeypatch.setattr(NotificationService, "http_open", FakeHTTP)
    monkeypatch.setattr(NotificationService, "_last_sent", {})
    FakeSMTP.sent.clear()
    FakeHTTP.sent.clear()
    snap = tmp_path / "snap.jpg"
    snap.write_bytes(JPEG)
    return {"snap": str(snap), "tmp": tmp_path}


def fire(env, source="cam1.mp4", conf=0.9, label="Robbery", mode="accurate", respect=True, snapshot=True):
    t = NotificationService.trigger_alerts(filename=source, primary_prediction="Violent", detected_category=label,
                                           confidence_score=conf, respect_settings_threshold=respect, mode=mode,
                                           peak={"t_start": 41.87, "t_end": 43.8},
                                           snapshot_path=env["snap"] if snapshot else None, source=source)
    t.join(5)


def test_message_content():
    t = alert_text({"label": "Robbery", "confidence": 0.664, "mode": "accurate",
                    "peak": {"t_start": 41.87, "t_end": 43.8}, "filename": "Robbery102_x264.mp4",
                    "timestamp": "2026-12-06 19:30:00"})
    for part in ("Robbery", "66.4%", "accurate (SigLIP2-so400m)", "0:42–0:44", "Robbery102_x264.mp4",
                 "2026-12-06 19:30:00"):
        assert part in t["body"] and part in t["caption"]
    assert t["subject"] == "VioDetect alert: Robbery (66%)"


def test_email_and_telegram_carry_text_and_snapshot(env):
    fire(env)
    assert len(FakeSMTP.sent) == 1 and len(FakeHTTP.sent) == 1
    m = email.message_from_string(FakeSMTP.sent[0]["msg"])
    assert m["To"] == "receiver@example.org" and "Robbery" in m["Subject"]
    parts = {p.get_content_type(): p for p in m.walk()}
    assert parts["image/jpeg"].get_payload(decode=True) == JPEG
    body = parts["text/plain"].get_payload(decode=True).decode()
    assert "Peak in video: 0:42–0:44" in body and "Mode: accurate" in body
    tg = FakeHTTP.sent[0]
    assert tg["url"].endswith("/sendPhoto") and JPEG in tg["data"] and b"Robbery" in tg["data"]
    assert b"12345" in tg["data"]


def test_without_snapshot_telegram_sends_text(env):
    fire(env, snapshot=False)
    assert FakeHTTP.sent[0]["url"].endswith("/sendMessage")
    assert "image/jpeg" not in {p.get_content_type() for p in email.message_from_string(FakeSMTP.sent[0]["msg"]).walk()}


def test_cooldown_per_source(env, monkeypatch):
    fire(env, source="cam1.mp4")
    fire(env, source="cam1.mp4")                       # within 60 s -> suppressed
    fire(env, source="cam2.mp4")                       # other source -> sent
    assert len(FakeSMTP.sent) == 2
    monkeypatch.setattr(Config, "ALERT_COOLDOWN_S", 0.2)
    time.sleep(0.3)
    fire(env, source="cam1.mp4")                       # cooldown over -> sent again
    assert len(FakeSMTP.sent) == 3


def test_thresholds_fast_bypasses_settings_accurate_respects(env):
    fire(env, conf=0.5, respect=True, source="a.mp4")            # accurate, below settings 0.6 -> no alert
    assert FakeSMTP.sent == []
    fire(env, conf=0.5, respect=False, mode="fast", label="Suspicious activity", source="b.mp4")
    assert len(FakeSMTP.sent) == 1                                # fast: gated by its own validated threshold


def test_missing_credentials_skip_quietly(env, monkeypatch):
    monkeypatch.setattr(Config, "SMTP_PASSWORD", "")
    monkeypatch.setattr(Config, "TELEGRAM_BOT_TOKEN", "")
    fire(env)
    assert FakeSMTP.sent == [] and FakeHTTP.sent == []


def test_job_to_alert_with_snapshot_end_to_end(env, monkeypatch):
    """Fake engine -> job queue -> snapshot stored -> on_job_done -> fake senders; API never exposes the path."""
    from app import create_app
    from services.v3_engine import legacy_block

    class Engine:
        def process(self, path, mode, progress):
            a = {"mode": mode, "model": {"name": "app_q2", "bundle_commit": "abc"},
                 "decision": {"tier": "class", "label": "Robbery", "confidence": 0.9},
                 "top3": [{"class": "Robbery", "p": 0.9}, {"class": "Burglary", "p": 0.05}, {"class": "Stealing", "p": 0.02}],
                 "binary": {"p_anomalous": 0.98, "violent": True, "threshold": 0.75},
                 "timeline": [], "peak": {"segment": 22, "score": 0.99, "t_start": 41.87, "t_end": 43.8},
                 "video": {"duration_s": 60.9}, "_snapshot_jpeg": JPEG, "snapshot": {"frame": 1310, "t": 43.67}}
            a["legacy"] = legacy_block(a)
            return a

        def status(self):
            return {}

    monkeypatch.setattr(Config, "ALERTS_ENABLED", True)
    app = create_app(engine=Engine(), upload_dir=str(env["tmp"] / "up"))
    app.extensions["viodetect_v3"]["queue"].snapshot_dir = env["tmp"] / "snaps"
    (env["tmp"] / "snaps").mkdir()
    c = app.test_client()
    try:
        jid = c.post("/api/v3/analyze", data={"file": (io.BytesIO(b"v"), "Robbery102_x264.mp4"), "mode": "accurate"},
                     content_type="multipart/form-data").get_json()["job_id"]
        for _ in range(200):
            j = c.get(f"/api/v3/jobs/{jid}").get_json()
            if j["status"] in ("done", "failed"):
                break
            time.sleep(0.05)
        assert j["status"] == "done"
        assert "path" not in j["result"]["snapshot"] and j["result"]["snapshot"]["url"].endswith("/snapshot")
        r = c.get(j["result"]["snapshot"]["url"])
        assert r.status_code == 200 and r.data == JPEG and r.mimetype == "image/jpeg"
        for _ in range(100):
            if FakeSMTP.sent and FakeHTTP.sent:
                break
            time.sleep(0.05)
        m = email.message_from_string(FakeSMTP.sent[0]["msg"])
        assert {p.get_content_type() for p in m.walk()} >= {"text/plain", "image/jpeg"}
        assert "Robbery102_x264.mp4" in m.get_payload()[0].get_payload(decode=True).decode()
    finally:
        app.extensions["viodetect_v3"]["queue"].stop()


def test_snapshot_from_real_video():
    from inference.video_features import snapshot_jpeg
    from training.v3.common.env import V3_DIR
    raw = V3_DIR / "data" / "raw" / "Robbery" / "Robbery102_x264.mp4"
    if not raw.exists():
        pytest.skip("raw video not present")
    s = snapshot_jpeg(raw, 22)
    assert s["jpeg"][:2] == b"\xff\xd8" and len(s["jpeg"]) > 2000
    assert 41.8 <= s["t"] <= 43.9                                   # inside segment 22 (41.9-43.8 s)
