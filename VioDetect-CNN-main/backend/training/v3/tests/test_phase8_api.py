"""Phase 8.1: console endpoints (fake engine, tmp database, no real alerts, no GPU)."""
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase7_api import FakeEngine, answer, client_factory, poll, upload  # noqa: E402,F401

from config import Config  # noqa: E402
from services import incident_service  # noqa: E402
from services.incident_service import GroundTruth, severity, timestamp_utc  # noqa: E402

VIDEO = b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 40     # 10 KB of fake "video"


class SnapEngine(FakeEngine):
    """Fake engine that also returns a peak snapshot, like the real one."""

    def __init__(self, fast_violent=True):
        super().__init__()
        self.fast_violent = fast_violent

    def process(self, path, mode, progress):
        progress("features", 0.5)
        a = answer(mode, label=None if mode == "fast" else "Robbery", p_anom=0.97 if self.fast_violent else 0.2)
        a["_snapshot_jpeg"] = b"\xff\xd8fakejpeg\xff\xd9"
        return a


def analysed(client, name="Robbery102_x264.mp4", mode="fast", data=VIDEO):
    r = client.post("/api/v3/analyze", data=upload(name, data, mode=mode), content_type="multipart/form-data")
    assert r.status_code == 202
    j = poll(client, r.get_json()["job_id"])
    assert j["status"] == "done", j
    return j


def insert_legacy(db, primary="Non-Violent", category="NormalVideos", ts="2026-11-02 17:51:24"):
    with sqlite3.connect(db) as c:
        cur = c.execute("INSERT INTO detections (filename, primary_prediction, detected_category, confidence_score, "
                        "timestamp) VALUES ('Live Webcam Frame', ?, ?, 0.65, ?)", (primary, category, ts))
        return cur.lastrowid


# ------------------------------------------------------------------------------------------- pure helpers
def test_severity_rules():
    assert severity("Violent", "Suspicious activity") == "CRITICAL"
    assert severity("Violent", "NormalVideos") == "CRITICAL"
    assert severity("Non-Violent", "Robbery") == "REVIEW"           # not flagged, crime class first
    assert severity("Non-Violent", "NormalVideos") == "CLEAR"
    assert severity(None, None) == "CLEAR"


def test_timestamp_is_sent_as_utc():
    assert timestamp_utc("2026-11-02 17:51:24") == "2026-11-02T17:51:24Z"
    assert timestamp_utc(None) is None


def test_ground_truth_needs_name_and_sha256(tmp_path):
    vid = tmp_path / "Robbery102_x264.mp4"
    vid.write_bytes(VIDEO)
    sha = hashlib.sha256(VIDEO).hexdigest()
    man = tmp_path / "manifest.csv"
    man.write_text("video_id,class_name,rel_path,anomaly_split,sha256,size_bytes\n"
                   f"Robbery102_x264,Robbery,raw/Robbery/Robbery102_x264.mp4,test,{sha},{len(VIDEO)}\n"
                   f"Robbery001_x264,Robbery,raw/Robbery/Robbery001_x264.mp4,train,{sha},{len(VIDEO)}\n",
                   encoding="utf-8")
    gt = GroundTruth(man)
    assert gt.lookup(vid) == {"class": "Robbery", "split": "UCF-Crime Anomaly_Test", "video_id": "Robbery102_x264"}
    other = tmp_path / "x" / "Robbery102_x264.mp4"                  # same name, different bytes
    other.parent.mkdir()
    other.write_bytes(VIDEO[:-1] + b"\x01")
    assert gt.lookup(other) is None
    train = tmp_path / "Robbery001_x264.mp4"                         # train split: never ground truth
    train.write_bytes(VIDEO)
    assert gt.lookup(train) is None
    assert gt.lookup(None) is None


def test_real_manifest_knows_the_test_videos():
    gt = GroundTruth()
    names = gt._load()
    assert len({n for n in names}) >= 240          # 290 test rows; some Normal names repeat across collections
    assert names["Robbery102_x264.mp4"][0]["class"] == "Robbery"
    assert "Normal_Videos037_x264.mp4" not in names                  # a train video


# ------------------------------------------------------------------------------------------- API
def test_status_has_models_queue_and_yes_no_channels(client_factory, monkeypatch):
    monkeypatch.setattr(Config, "TELEGRAM_BOT_TOKEN", "secret-token-123")
    monkeypatch.setattr(Config, "SMTP_USERNAME", "")
    monkeypatch.setattr(Config, "SMTP_PASSWORD", "")
    monkeypatch.setattr(Config, "ALERTS_ENABLED", True)
    c, app, _ = client_factory()
    with sqlite3.connect(Config.DB_PATH) as db:
        db.execute("UPDATE settings SET telegram_enabled=1, telegram_chat_id='999', email_enabled=1, "
                   "email_receiver='a@b.c', browser_enabled=1, confidence_threshold=0.6 WHERE id=1")
    r = c.get("/api/v3/status")
    assert r.status_code == 200
    s = r.get_json()
    assert s["online"] is True and s["queue"] == {"queued": 0, "running": None}
    assert s["modes"]["fast"]["loaded"] is True
    tg, em = s["alerts"]["channels"]["telegram"], s["alerts"]["channels"]["email"]
    assert tg == {"enabled": True, "destination_set": True, "credentials_set": True, "missing_env": [],
                  "will_send": True}
    assert em["will_send"] is False and em["missing_env"] == ["SMTP_USERNAME", "SMTP_PASSWORD"]
    assert s["alerts"]["cooldown_s"] == Config.ALERT_COOLDOWN_S and s["alerts"]["settings_threshold"] == 0.6
    body = r.get_data(as_text=True)
    for secret in ("secret-token-123", "999", "a@b.c"):                 # yes/no only, never the values
        assert secret not in body


def test_status_off_when_server_alerts_disabled(client_factory, monkeypatch):
    monkeypatch.setattr(Config, "TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setattr(Config, "ALERTS_ENABLED", False)
    c, _, _ = client_factory()
    with sqlite3.connect(Config.DB_PATH) as db:
        db.execute("UPDATE settings SET telegram_enabled=1, telegram_chat_id='1' WHERE id=1")
    s = c.get("/api/v3/status").get_json()
    assert s["alerts"]["server_alerts_enabled"] is False
    assert s["alerts"]["channels"]["telegram"]["will_send"] is False


def test_real_engine_status_reads_thresholds_from_bundles():
    """Without loading any model: the thresholds shown per mode come from the bundle manifests."""
    pytest.importorskip("torch")
    from inference.bundles import bundle_dir
    if not (bundle_dir("fast") / "manifest.json").exists():
        pytest.skip("model bundles not built on this machine")
    from services.v3_engine import V3Engine
    st = V3Engine(device="cpu", preload=()).status()
    assert round(st["modes"]["fast"]["binary_threshold"], 2) == 0.71
    assert round(st["modes"]["accurate"]["binary_threshold"], 2) == 0.75
    assert st["modes"]["fast"]["loaded"] is False and st["modes"]["accurate"]["segments"] == 8


def test_jobs_list_newest_first(client_factory):
    c, _, _ = client_factory(SnapEngine())
    a = analysed(c, "a.mp4")
    b = analysed(c, "b.mp4", mode="accurate")
    jobs = c.get("/api/v3/jobs?limit=5").get_json()
    assert [j["id"] for j in jobs[:2]] == [b["id"], a["id"]]
    assert jobs[0]["status"] == "done" and jobs[0]["detection_id"] == b["detection_id"]
    assert "result" not in jobs[0] and "path" not in str(jobs[0])
    assert c.get("/api/v3/jobs?limit=x").status_code == 400


def test_history_rows_carry_severity_legacy_and_file_urls(client_factory):
    c, app, _ = client_factory(SnapEngine())
    legacy_id = insert_legacy(Config.DB_PATH)
    j = analysed(c)
    rows = c.get("/history").get_json()
    by_id = {r["id"]: r for r in rows}
    v3row, old = by_id[j["detection_id"]], by_id[legacy_id]
    assert v3row["legacy"] is False and v3row["severity"] == "CRITICAL" and v3row["mode"] == "fast"
    assert v3row["video_url"] == f"/history/{v3row['id']}/video"
    assert v3row["snapshot_url"] == f"/history/{v3row['id']}/snapshot"
    assert v3row["top3"][0]["class"] == "Robbery" and v3row["timestamp_utc"].endswith("Z")
    assert old["legacy"] is True and old["severity"] == "CLEAR" and old["video_url"] is None
    assert old["timestamp_utc"] == "2026-11-02T17:51:24Z"
    for key in ("filename", "primary_prediction", "detected_category", "confidence_score", "timestamp"):
        assert key in old                                              # old pages keep working


def test_video_is_kept_and_served_with_range(client_factory):
    c, app, _ = client_factory(SnapEngine())
    j = analysed(c)
    did = j["detection_id"]
    r = c.get(f"/history/{did}/video")
    assert r.status_code == 200 and r.data == VIDEO and r.mimetype == "video/mp4"
    r = c.get(f"/history/{did}/video", headers={"Range": "bytes=10-19"})
    assert r.status_code == 206 and r.data == VIDEO[10:20]
    r = c.get(f"/history/{did}/snapshot")
    assert r.status_code == 200 and r.mimetype == "image/jpeg" and r.data.startswith(b"\xff\xd8")
    assert c.get("/history/99999/video").status_code == 404
    assert c.get("/history/99999/snapshot").status_code == 404


def test_delete_removes_row_video_and_snapshot_together(client_factory):
    c, app, _ = client_factory(SnapEngine())
    keep = analysed(c, "keep.mp4")
    gone = analysed(c, "gone.mp4")
    q = app.extensions["viodetect_v3"]["queue"]
    folder, snap = q.upload_dir / gone["id"], q.snapshot_dir / f"{gone['id']}.jpg"
    assert folder.is_dir() and snap.is_file()
    r = c.delete(f"/history/{gone['detection_id']}")
    assert r.status_code == 200 and r.get_json()["deleted_files"] == {"videos": 1, "snapshots": 1}
    assert not folder.exists() and not snap.exists()
    assert c.get(f"/history/{gone['detection_id']}").status_code == 404
    assert (q.upload_dir / keep["id"] / "keep.mp4").is_file()          # the other incident is untouched
    assert c.get(f"/history/{keep['detection_id']}/video").status_code == 200
    with sqlite3.connect(Config.DB_PATH) as db:                       # job unlinked from the deleted id
        assert db.execute("SELECT detection_id FROM analysis_jobs WHERE id=?", (gone["id"],)).fetchone() == (None,)
    assert c.delete(f"/history/{gone['detection_id']}").status_code == 404


def test_clear_all_removes_every_stored_file(client_factory):
    c, app, _ = client_factory(SnapEngine())
    a, b = analysed(c, "a.mp4"), analysed(c, "b.mp4")
    insert_legacy(Config.DB_PATH)
    r = c.delete("/history")
    assert r.status_code == 200 and r.get_json()["deleted_files"] == {"videos": 2, "snapshots": 2}
    assert c.get("/history").get_json() == []
    n = analysed(c, "new.mp4")                                         # ids restart; no stale job link
    row = c.get(f"/history/{n['detection_id']}").get_json()
    assert row["filename"] == "new.mp4" and row["video_url"]


def test_detail_has_ground_truth_only_for_known_test_video(client_factory, monkeypatch, tmp_path):
    sha = hashlib.sha256(VIDEO).hexdigest()
    man = tmp_path / "manifest.csv"
    man.write_text("video_id,class_name,rel_path,anomaly_split,sha256,size_bytes\n"
                   f"Robbery102_x264,Robbery,raw/Robbery/Robbery102_x264.mp4,test,{sha},{len(VIDEO)}\n",
                   encoding="utf-8")
    monkeypatch.setattr(incident_service, "GROUND_TRUTH", GroundTruth(man))
    c, _, _ = client_factory(SnapEngine())
    known = analysed(c, "Robbery102_x264.mp4")
    renamed = analysed(c, "my_clip.mp4")                               # same bytes, unknown name
    altered = analysed(c, "Robbery102_x264.mp4", data=VIDEO + b"x")    # known name, other bytes
    gt = lambda j: c.get(f"/history/{j['detection_id']}").get_json()["ground_truth"]  # noqa: E731
    assert gt(known)["class"] == "Robbery"
    assert gt(renamed) is None and gt(altered) is None


# ------------------------------------------------------------------------------------------- 8.3
def test_uncertain_flagged_alert_is_binary_gated_and_worded():
    """videoplayback_7.mp4 (2026-12-06): accurate, uncertain, Shooting 38% first, flagged violent -> must alert."""
    from services.v3_engine import alert_for
    a = answer("accurate", tier="uncertain", label=None, p_anom=0.99, thr=0.753, top1="Shooting")
    a["top3"][0]["p"] = 0.378
    got = alert_for(a)
    assert got["category"] == "Suspicious activity (type uncertain — most likely Shooting, 38%)"
    assert got["respect_settings_threshold"] is False and got["basis"] == "binary"
    assert got["confidence"] == 0.99 and got["threshold"] == 0.753


def test_alert_text_for_binary_basis():
    from services.notification_service import alert_text
    t = alert_text({"label": "Suspicious activity (type uncertain — most likely Shooting, 38%)", "confidence": 0.994,
                    "basis": "binary", "threshold": 0.753, "mode": "accurate", "peak": None,
                    "filename": "videoplayback_7.mp4", "timestamp": "2026-12-06 23:18:16"})
    assert t["subject"] == "VioDetect alert: Suspicious activity (type uncertain — most likely Shooting, 38%)"
    assert "Flagged violent: p = 0.99 (threshold 0.75)" in t["caption"]
    assert "Confidence:" not in t["caption"]
    c = alert_text({"label": "Robbery", "confidence": 0.664, "mode": "accurate", "peak": None,
                    "filename": "x.mp4", "timestamp": "t"})
    assert "Confidence: 66.4%" in c["caption"] and c["subject"].endswith("(66%)")


def test_on_job_done_sends_uncertain_flagged(client_factory, monkeypatch):
    monkeypatch.setattr(Config, "ALERTS_ENABLED", True)

    class UncertainEngine(SnapEngine):
        def process(self, path, mode, progress):
            a = answer(mode, tier="uncertain", label=None, p_anom=0.99, thr=0.753, top1="Shooting")
            a["_snapshot_jpeg"] = b"\xff\xd8x\xff\xd9"
            return a

    c, _, alerts = client_factory(UncertainEngine())
    analysed(c, "videoplayback_7.mp4", mode="accurate")
    assert len(alerts) == 1
    assert alerts[0]["detected_category"].startswith("Suspicious activity (type uncertain — most likely Shooting")
    assert alerts[0]["basis"] == "binary" and alerts[0]["respect_settings_threshold"] is False


def test_incident_detail_has_answer_details(client_factory):
    c, app, _ = client_factory(SnapEngine())
    j = analysed(c, "a.mp4", mode="accurate")
    inc = c.get(f"/history/{j['detection_id']}").get_json()
    d = inc["details"]
    assert d["binary"]["p_anomalous"] == 0.97 and d["binary"]["threshold"] == 0.71
    assert d["video"]["fps"] == 30.0 and d["decision"]["label"] == "Robbery"
    assert "path" not in json.dumps(d)
    legacy = c.get(f"/history/{insert_legacy(Config.DB_PATH)}").get_json()
    assert legacy["details"] is None
