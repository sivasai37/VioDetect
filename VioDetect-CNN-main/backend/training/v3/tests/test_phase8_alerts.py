"""Phase 8.4 decision (2026-12-06): every CRITICAL video sends an alert (fake senders; nothing is sent)."""
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase7_alerts import FakeHTTP, FakeSMTP, env  # noqa: E402,F401
from test_phase7_api import answer  # noqa: E402

from config import Config  # noqa: E402
from services.notification_service import NotificationService  # noqa: E402
from services.v3_engine import alert_for, legacy_block  # noqa: E402


def send(env, a, source="cam.mp4"):
    """Pass alert_for's result through the real sender path, as on_job_done does."""
    t = NotificationService.trigger_alerts(filename=source, primary_prediction="Violent", detected_category=a["category"],
                                           confidence_score=a["confidence"],
                                           respect_settings_threshold=a["respect_settings_threshold"],
                                           mode="accurate", peak=None, snapshot_path=env["snap"], source=source,
                                           basis=a.get("basis", "class"), threshold=a.get("threshold"),
                                           fallback=a.get("fallback"))
    t.join(5)
    return [m["data"] for m in FakeHTTP.sent]


def caption(data: bytes) -> str:
    return data.decode("utf-8", "replace")


def slider(v):
    with sqlite3.connect(Config.DB_PATH) as c:
        c.execute("UPDATE settings SET confidence_threshold=? WHERE id=1", (v,))


def test_class_at_or_above_slider_alerts_with_its_label(env):
    a = alert_for(answer("accurate", tier="class", label="Robbery", conf=0.66, p_anom=0.97, thr=0.753))
    sent = send(env, a)
    assert len(sent) == 1 and "Detected: Robbery" in caption(sent[0]) and "Confidence: 66.0%" in caption(sent[0])


def test_class_below_slider_alerts_as_suspicious_activity(env):
    slider(0.8)
    a = alert_for(answer("accurate", tier="class", label="Robbery", conf=0.66, p_anom=0.97, thr=0.753))
    sent = send(env, a)
    assert len(sent) == 1
    text = caption(sent[0])
    assert "Detected: Suspicious activity (most likely Robbery, 60%)" in text
    assert "Flagged violent: p = 0.97 (threshold 0.75)" in text


def test_named_class_below_slider_and_flag_not_reached_still_alerts(env):
    """CRITICAL through the crime class alone: the flag line says it was not reached."""
    slider(0.9)
    a = alert_for(answer("accurate", tier="group", label="Theft", conf=0.70, p_anom=0.50, thr=0.753))
    assert legacy_block(answer("accurate", tier="group", label="Theft", conf=0.70, p_anom=0.50, thr=0.753))[
        "Primary Prediction"] == "Violent"                                              # it is CRITICAL
    text = caption(send(env, a)[0])
    assert "Suspicious activity (most likely Robbery, 60%)" in text
    assert "Violence flag: p = 0.50 (threshold 0.75, not reached)" in text


def test_normal_class_while_flag_fires_alerts(env):
    a = alert_for(answer("accurate", tier="class", label="NormalVideos", conf=0.7, p_anom=0.9, thr=0.753,
                         top1="NormalVideos"))
    assert a["respect_settings_threshold"] is False
    assert "Detected: Suspicious activity (most likely Normal, 60%)" in caption(send(env, a)[0])


def test_uncertain_flagged_alerts_unflagged_does_not(env):
    a = alert_for(answer("accurate", tier="uncertain", label=None, p_anom=0.99, thr=0.753, top1="Shooting"))
    assert "Suspicious activity (most likely Shooting, 60%)" in caption(send(env, a)[0])
    assert alert_for(answer("accurate", tier="uncertain", label=None, p_anom=0.3, thr=0.753)) is None
    assert alert_for(answer("accurate", tier="class", label="NormalVideos", p_anom=0.3, thr=0.753)) is None


def test_cooldown_still_applies_to_fallback_alerts(env):
    slider(0.95)
    a = alert_for(answer("accurate", tier="class", label="Robbery", conf=0.66, p_anom=0.97, thr=0.753))
    send(env, dict(a), source="same.mp4")
    assert len(send(env, dict(a), source="same.mp4")) == 1                            # second one suppressed


def test_every_critical_combination_alerts():
    """Exhaustive over tiers x flag x labels: CRITICAL (legacy "Violent") <=> an alert."""
    for tier, label in [("class", "Robbery"), ("group", "Theft"), ("class", "NormalVideos"), ("uncertain", None)]:
        for p in (0.2, 0.99):
            a = answer("accurate", tier=tier, label=label, conf=0.7, p_anom=p, thr=0.753)
            critical = legacy_block(a)["Primary Prediction"] == "Violent"
            assert (alert_for(a) is not None) == critical, (tier, label, p)
