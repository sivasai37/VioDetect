"""Phase 7.4: DB migration (with backup) and the one-at-a-time analysis job queue.

Runs only on copies in tmp_path (never the live database.db) with a fake processor (no GPU).
"""
import filecmp
import shutil
import sqlite3
import sys
import threading
import time
from pathlib import Path

import pytest

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from database.database import DETECTION_V3_COLUMNS, init_db, migrate_v3  # noqa: E402
from services.history_service import HistoryService  # noqa: E402
from services.job_service import JobQueue  # noqa: E402

LIVE_DB = BACKEND / "database.db"


def fake_result(mode="fast", label="Robbery"):
    return {"mode": mode, "model": {"name": "app_fast_t2_siglip", "bundle_commit": "19d90f3abc"},
            "decision": {"tier": "top3_only", "label": None, "confidence": 0.61},
            "top3": [{"class": label, "p": 0.61}, {"class": "Burglary", "p": 0.2}, {"class": "Stealing", "p": 0.1}],
            "timeline": [{"segment": 1, "score": 0.9, "t_start": 0.0, "t_end": 2.0}],
            "binary": {"p_anomalous": 0.97, "violent": True, "threshold": 0.71},
            "video": {"duration_s": 63.2},
            "legacy": {"Primary Prediction": "Violent", "Detected Category": "Suspicious activity",
                       "Confidence Score": 0.97}}


def wait(q, job_id, timeout=20.0):
    t = time.time()
    while time.time() - t < timeout:
        j = q.get(job_id)
        if j["status"] in ("done", "failed"):
            return j
        time.sleep(0.05)
    raise TimeoutError(job_id)


def _rows(db):
    with sqlite3.connect(db) as c:
        return c.execute("SELECT id, filename, primary_prediction, detected_category, confidence_score, timestamp "
                         "FROM detections ORDER BY id").fetchall()


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "database.db"
    init_db(str(p))
    return str(p)


def _pre_v3_db():
    """The live DB as it was before the v3 migration: the oldest backup, else the live file if not migrated yet."""
    backups = sorted(BACKEND.glob("database.db.bak-*"))
    if backups:
        return backups[0]
    if LIVE_DB.exists():
        with sqlite3.connect(LIVE_DB) as c:
            if "mode" not in {r[1] for r in c.execute("PRAGMA table_info(detections)")}:
                return LIVE_DB
    pytest.skip("no pre-migration copy of the live database")


def test_migration_on_copy_of_live_db_keeps_rows_and_backs_up(tmp_path):
    src = _pre_v3_db()
    copy = tmp_path / "database.db"
    shutil.copy2(src, copy)
    original = tmp_path / "original.db"
    shutil.copy2(src, original)
    before = _rows(copy)

    info = migrate_v3(str(copy))
    assert info["changed"] and info["rows"] == len(before)
    assert filecmp.cmp(info["backup"], original, shallow=False)           # byte-identical backup
    assert _rows(copy) == before                                          # every old row unchanged
    with sqlite3.connect(copy) as c:
        cols = {r[1]: r[2] for r in c.execute("PRAGMA table_info(detections)")}
        assert all(cols[n] == t for n, t in DETECTION_V3_COLUMNS)
        assert c.execute("SELECT COUNT(*) FROM detections WHERE mode IS NOT NULL").fetchone()[0] == 0
        assert c.execute("SELECT name FROM sqlite_master WHERE name='analysis_jobs'").fetchone()

    backups = sorted(tmp_path.glob("database.db.bak-*"))
    assert migrate_v3(str(copy)) == {"changed": False, "backup": None}    # idempotent, no second backup
    assert sorted(tmp_path.glob("database.db.bak-*")) == backups


def test_old_and_new_inserts_after_migration(db):
    old_id = HistoryService.save_detection("a.mp4", "Violent", "Fighting", 0.8, db_path=db)
    new_id = HistoryService.save_detection("b.mp4", "Violent", "Robbery", 0.9, db_path=db, mode="accurate",
                                           decision_tier="class", duration_s=12.5)
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT mode FROM detections WHERE id=?", (old_id,)).fetchone() == (None,)
        assert c.execute("SELECT mode, decision_tier, duration_s FROM detections WHERE id=?",
                         (new_id,)).fetchone() == ("accurate", "class", 12.5)
    with pytest.raises(ValueError, match="unknown"):
        HistoryService.save_detection("c.mp4", "Violent", "Robbery", 0.9, db_path=db, not_a_column=1)


def test_job_runs_and_saves_detection(db, tmp_path):
    seen = {}

    def proc(path, mode, progress):
        seen["bytes"] = path.read_bytes()
        progress("features", 0.5)
        return fake_result(mode)

    done = []
    q = JobQueue(proc, db_path=db, upload_dir=str(tmp_path / "up"), on_done=lambda j, r, d: done.append(d))
    try:
        jid = q.submit(lambda dest: dest.write_bytes(b"video"), "clip.mp4", "fast")
        j = wait(q, jid)
    finally:
        q.stop()
    assert j["status"] == "done" and j["progress"] == 1.0 and seen["bytes"] == b"video"
    assert j["result"]["top3"][0]["class"] == "Robbery" and j["result"]["processing_s"] >= 0
    assert (tmp_path / "up" / jid / "clip.mp4").read_bytes() == b"video"  # kept until the row is deleted (8.1)
    with sqlite3.connect(db) as c:
        row = c.execute("SELECT filename, primary_prediction, detected_category, mode, decision_tier, model_version "
                        "FROM detections WHERE id=?", (j["detection_id"],)).fetchone()
    assert row == ("clip.mp4", "Violent", "Robbery", "fast", "top3_only", "app_fast_t2_siglip@19d90f3")
    assert done == [j["detection_id"]]


def test_failed_job_keeps_upload_and_error(db, tmp_path):
    def proc(path, mode, progress):
        raise RuntimeError("cannot decode")

    q = JobQueue(proc, db_path=db, upload_dir=str(tmp_path / "up"))
    try:
        jid = q.submit(lambda dest: dest.write_bytes(b"x"), "bad.mp4", "accurate")
        j = wait(q, jid)
    finally:
        q.stop()
    assert j["status"] == "failed" and "cannot decode" in j["error"] and j["detection_id"] is None
    assert (tmp_path / "up" / "_failed" / jid / "bad.mp4").exists()


def test_one_job_at_a_time_in_fifo_order(db, tmp_path):
    active, peak, order = [0], [0], []
    lock = threading.Lock()

    def proc(path, mode, progress):
        with lock:
            active[0] += 1
            peak[0] = max(peak[0], active[0])
            order.append(path.name)
        time.sleep(0.2)
        with lock:
            active[0] -= 1
        return fake_result(mode)

    q = JobQueue(proc, db_path=db, upload_dir=str(tmp_path / "up"))
    try:
        ids = [q.submit(lambda dest: dest.write_bytes(b"v"), f"v{i}.mp4", "fast") for i in range(3)]
        assert q.get(ids[2])["status"] == "queued" and q.get(ids[2])["position_in_queue"] in (1, 2)
        jobs = [wait(q, i) for i in ids]
    finally:
        q.stop()
    assert peak[0] == 1 and order == ["v0.mp4", "v1.mp4", "v2.mp4"]
    assert all(j["status"] == "done" for j in jobs)


def test_restart_marks_unfinished_jobs_failed_and_moves_upload(db, tmp_path):
    up = tmp_path / "up"
    (up / "abc").mkdir(parents=True)
    (up / "abc" / "v.mp4").write_bytes(b"v")
    with sqlite3.connect(db) as c:
        c.execute("INSERT INTO analysis_jobs (id, filename, mode, status) VALUES ('abc', 'v.mp4', 'fast', 'running')")
    q = JobQueue(lambda *a: fake_result(), db_path=db, upload_dir=str(up), start=False)
    assert q.recovered == 1
    j = q.get("abc")
    assert j["status"] == "failed" and "restarted" in j["error"]
    assert (up / "_crashed" / "abc" / "v.mp4").exists() and not (up / "abc").exists()


def test_result_rebuilt_from_db_after_restart(db, tmp_path):
    q = JobQueue(lambda p, m, pr: fake_result(m), db_path=db, upload_dir=str(tmp_path / "up"))
    try:
        jid = q.submit(lambda dest: dest.write_bytes(b"v"), "v.mp4", "fast")
        wait(q, jid)
    finally:
        q.stop()
    q2 = JobQueue(lambda *a: fake_result(), db_path=db, upload_dir=str(tmp_path / "up"), start=False)
    r = q2.get(jid)["result"]
    assert r["partial"] and r["top3"][0]["class"] == "Robbery" and r["decision"]["tier"] == "top3_only"
