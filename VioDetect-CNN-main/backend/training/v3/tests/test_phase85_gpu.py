"""Phase 8.5 (item 7, plan A): accurate mode is unloaded after N idle minutes, never while a job runs or waits.

No GPU, no model files: the engine is built with preload=() on CPU and given fake model entries; a fake clock
stands in for time. The queue runs on a tmp database with a fake processor.
"""
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase7_api import FakeEngine, client_factory  # noqa: E402,F401
from test_phase7_jobs import db, fake_result, wait  # noqa: E402,F401

from config import Config  # noqa: E402
from services import v3_engine  # noqa: E402
from services.job_service import JobQueue  # noqa: E402
from services.v3_engine import V3Engine  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def engine(idle_min=10, loaded=("fast", "accurate")):
    clock = Clock()
    e = V3Engine(device="cpu", preload=(), idle_min=idle_min, clock=clock)
    for m in loaded:                                   # stand-ins for {"ens", "enc", ...}
        e._models[m] = {"ens": object(), "enc": object(), "load_s": 1.0, "warmup_s": 0.1}
        e._last_used[m] = clock()
    return e, clock


# ------------------------------------------------------------------------------------------- engine rules
def test_default_is_10_minutes_from_config(monkeypatch):
    src = (Path(__file__).resolve().parents[3] / "config.py").read_text(encoding="utf-8")
    assert "os.environ.get('VIODETECT_ACCURATE_IDLE_MIN', 10)" in src          # default 10 min, env override
    monkeypatch.setattr(Config, "ACCURATE_IDLE_MIN", 7.0)
    assert V3Engine(device="cpu", preload=()).idle_min == 7.0


def test_accurate_unloaded_after_idle_minutes_not_before():
    e, clock = engine(idle_min=10)
    clock.t += 9 * 60 + 59
    assert e.unload_idle() == []
    assert "accurate" in e._models
    clock.t += 1
    assert e.unload_idle() == ["accurate"]
    assert "accurate" not in e._models
    assert "fast" in e._models                         # fast is never unloaded
    assert e.unload_idle() == []                       # nothing left to unload


def test_zero_means_never():
    e, clock = engine(idle_min=0)
    clock.t += 24 * 3600
    assert e.unload_idle() == []
    assert "accurate" in e._models


def test_a_job_resets_the_idle_timer(monkeypatch):
    e, clock = engine(idle_min=10)
    monkeypatch.setattr(e, "_process", lambda path, mode, progress, t0: {"ok": True})
    clock.t += 9 * 60
    e.process(Path("x.mp4"), "accurate", lambda *a: None)
    clock.t += 9 * 60                                  # 18 min since load, 9 since the last job
    assert e.unload_idle() == []
    clock.t += 60
    assert e.unload_idle() == ["accurate"]


def test_status_shows_countdown_then_unloaded(monkeypatch):
    monkeypatch.setattr(v3_engine, "read_manifest", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    e, clock = engine(idle_min=10)
    monkeypatch.setattr(e, "_models", {m: dict(v, ens=type("E", (), {"manifest": {
        "name": m, "feature_contract": {"x": {}}, "segments": 8, "decision": {"kind": "k"},
        "binary_threshold": 0.75}})()) for m, v in e._models.items()})
    clock.t += 4 * 60
    acc = e.status()["modes"]["accurate"]
    assert acc["loaded"] is True and acc["idle_unload_min"] == 10 and acc["unload_in_s"] == 360
    assert "idle_unload_min" not in e.status()["modes"]["fast"]
    clock.t += 6 * 60
    e.unload_idle()
    acc = e.status()["modes"]["accurate"]
    assert acc["loaded"] is False and "unloaded_at" in acc and "unload_in_s" not in acc


def test_reload_clears_the_unloaded_mark(monkeypatch):
    e, clock = engine(idle_min=10)
    clock.t += 600
    e.unload_idle()
    assert "accurate" in e._unloaded_idle

    class Ens:
        manifest = {"feature_contract": {"so400m": {"model_id": "m", "model_revision": "r"}}}

    monkeypatch.setattr(v3_engine.HeadEnsemble, "for_mode", classmethod(lambda cls, mode, device: Ens()))
    monkeypatch.setattr(v3_engine, "SiglipVisionEncoder", lambda *a, **k: object())
    monkeypatch.setattr(V3Engine, "_warm_up", staticmethod(lambda ens, enc: None))
    e.load("accurate")
    assert "accurate" in e._models and "accurate" not in e._unloaded_idle


# ------------------------------------------------------------------------------------------- queue rules
def test_queue_calls_idle_hook_when_idle(db, tmp_path):
    called = threading.Event()
    q = JobQueue(lambda p, m, prog: fake_result(m), db_path=db, upload_dir=str(tmp_path / "up"),
                 snapshot_dir=str(tmp_path / "snap"), on_idle=called.set, idle_poll_s=0.05)
    try:
        assert called.wait(5)
    finally:
        q.stop(5)


def test_queue_never_calls_idle_hook_while_a_job_runs_or_waits(db, tmp_path):
    release = threading.Event()
    running = threading.Event()
    calls = []

    def slow(path, mode, progress):
        running.set()
        release.wait(10)
        return fake_result(mode)

    def on_idle():
        calls.append(("idle", running.is_set() and not release.is_set()))

    q = JobQueue(slow, db_path=db, upload_dir=str(tmp_path / "up"), snapshot_dir=str(tmp_path / "snap"),
                 on_idle=on_idle, idle_poll_s=0.02)
    try:
        j1 = q.submit(lambda p: p.write_bytes(b"v"), "a.mp4", "accurate")
        assert running.wait(5)
        calls.clear()                                  # idle calls before the first job are correct; from here none
        j2 = q.submit(lambda p: p.write_bytes(b"v"), "b.mp4", "accurate")   # waits behind j1
        time.sleep(0.3)                                # many poll periods while j1 runs and j2 waits
        assert calls == []
        release.set()
        assert wait(q, j1)["status"] == "done" and wait(q, j2)["status"] == "done"
        t = time.time()
        while not calls and time.time() - t < 5:
            time.sleep(0.02)
        assert calls and all(during_job is False for _, during_job in calls)
    finally:
        release.set()
        q.stop(5)


def test_idle_hook_skipped_when_a_job_is_pending(db, tmp_path):
    calls = []
    q = JobQueue(lambda p, m, prog: fake_result(m), db_path=db, upload_dir=str(tmp_path / "up"),
                 snapshot_dir=str(tmp_path / "snap"), on_idle=lambda: calls.append(1), start=False)
    q._pending.append("someone")
    q._idle()
    assert calls == []
    q._pending.clear()
    q._idle()
    assert calls == [1]


def test_idle_hook_error_does_not_stop_the_worker(db, tmp_path):
    def boom():
        raise RuntimeError("unload failed")

    q = JobQueue(lambda p, m, prog: fake_result(m), db_path=db, upload_dir=str(tmp_path / "up"),
                 snapshot_dir=str(tmp_path / "snap"), on_idle=boom, idle_poll_s=0.02)
    try:
        time.sleep(0.1)
        j = q.submit(lambda p: p.write_bytes(b"v"), "a.mp4", "fast")
        assert wait(q, j)["status"] == "done"
    finally:
        q.stop(5)


# ------------------------------------------------------------------------------------------- status route
class GpuEngine(FakeEngine):
    def status(self):
        return {"device": "cuda",
                "gpu_memory": {"allocated_mb": 1029, "peak_allocated_mb": 1233, "reserved_mb": 1302,
                               "device_used_mb": 2048, "device_total_mb": 2048},
                "modes": {"fast": {"loaded": True},
                          "accurate": {"loaded": False, "idle_unload_min": 10, "unloaded_at": "2026-12-08 10:00:00"}}}


def test_status_route_reports_model_memory_and_unloaded_state(client_factory):
    client, _, _ = client_factory(GpuEngine())
    st = client.get("/api/v3/status").get_json()
    assert st["gpu"] == {"used_mb": 2048, "total_mb": 2048, "models_mb": 1029}
    assert st["modes"]["accurate"]["unloaded_at"] == "2026-12-08 10:00:00"
    assert st["modes"]["accurate"]["idle_unload_min"] == 10
