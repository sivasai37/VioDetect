import shutil
import sqlite3
import time
from typing import Dict, Optional

from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

# Phase 7 (v3 app), approved 2026-12-06 (docs/v3_phase7_plan.md §4): additive only, all nullable, so rows
# written by the old app and every existing query keep working.
DETECTION_V3_COLUMNS = [
    ("mode", "TEXT"),            # fast | accurate (NULL = legacy CNN row)
    ("model_version", "TEXT"),   # bundle name + git commit
    ("decision_tier", "TEXT"),   # class | group | uncertain | top3_only
    ("group_label", "TEXT"),     # Theft / Violence / Fire / ...
    ("top3_json", "TEXT"),       # JSON [{class, p}]
    ("timeline_json", "TEXT"),   # JSON [{segment, score, t_start, t_end}]
    ("duration_s", "REAL"),      # video length
    ("processing_s", "REAL"),    # wall time of the analysis
]

CREATE_ANALYSIS_JOBS = """
CREATE TABLE IF NOT EXISTS analysis_jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    stage TEXT,
    progress REAL DEFAULT 0,
    error TEXT,
    detection_id INTEGER REFERENCES detections(id),
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    started_at DATETIME,
    finished_at DATETIME
);
"""


def get_db_connection(db_path: Optional[str] = None) -> sqlite3.Connection:
    """
    Creates and returns a connection to the SQLite database.
    Sets row_factory to sqlite3.Row for dictionary-like results.
    """
    conn = sqlite3.connect(db_path or Config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _missing_v3_parts(conn: sqlite3.Connection) -> Dict[str, object]:
    cols = {r[1] for r in conn.execute("PRAGMA table_info(detections)")}
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return {"columns": [(c, t) for c, t in DETECTION_V3_COLUMNS if c not in cols],
            "analysis_jobs": "analysis_jobs" not in tables}


def migrate_v3(db_path: Optional[str] = None) -> Dict[str, object]:
    """
    Adds the Phase 7 columns to ``detections`` and the ``analysis_jobs`` table if they are missing.

    Before changing anything, the database file is **copied** to ``<db>.bak-<YYYYmmdd-HHMMSS>``.
    Idempotent: a database that already has everything is left untouched and no backup is made.
    All statements run in one transaction; row counts are checked afterwards.
    """
    db_path = db_path or Config.DB_PATH
    with get_db_connection(db_path) as conn:
        missing = _missing_v3_parts(conn)
        if not missing["columns"] and not missing["analysis_jobs"]:
            return {"changed": False, "backup": None}
        n_before = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]

    backup = f"{db_path}.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    shutil.copy2(db_path, backup)
    logger.info(f"Database backup before v3 migration: {backup}")

    conn = get_db_connection(db_path)
    try:
        conn.execute("BEGIN")
        for col, typ in missing["columns"]:
            conn.execute(f"ALTER TABLE detections ADD COLUMN {col} {typ}")
        if missing["analysis_jobs"]:
            conn.execute(CREATE_ANALYSIS_JOBS)
        n_after = conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0]
        if n_after != n_before:
            raise RuntimeError(f"row count changed during migration ({n_before} -> {n_after})")
        conn.commit()
    except Exception:
        conn.rollback()
        logger.critical(f"v3 migration failed and was rolled back; backup kept at {backup}", exc_info=True)
        raise
    finally:
        conn.close()
    logger.info(f"v3 migration done: added columns {[c for c, _ in missing['columns']]}, "
                f"analysis_jobs {'created' if missing['analysis_jobs'] else 'present'}; {n_before} rows kept.")
    return {"changed": True, "backup": backup, "columns_added": [c for c, _ in missing["columns"]],
            "analysis_jobs_created": missing["analysis_jobs"], "rows": n_before}


def init_db(db_path: Optional[str] = None) -> None:
    """
    Initializes the database schema if tables do not exist, then applies the v3 migration.
    """
    db_path = db_path or Config.DB_PATH
    logger.info(f"Initializing database at: {db_path}")
    create_detections_query = """
    CREATE TABLE IF NOT EXISTS detections (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT NOT NULL,
        primary_prediction TEXT NOT NULL,
        detected_category TEXT NOT NULL,
        confidence_score REAL NOT NULL,
        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
    );
    """

    create_settings_query = """
    CREATE TABLE IF NOT EXISTS settings (
        id INTEGER PRIMARY KEY CHECK (id = 1),
        email_enabled INTEGER DEFAULT 0,
        telegram_enabled INTEGER DEFAULT 0,
        browser_enabled INTEGER DEFAULT 0,
        confidence_threshold REAL DEFAULT 0.75,
        email_receiver TEXT DEFAULT '',
        telegram_chat_id TEXT DEFAULT ''
    );
    """

    seed_settings_query = """
    INSERT OR IGNORE INTO settings (id, email_enabled, telegram_enabled, browser_enabled, confidence_threshold, email_receiver, telegram_chat_id)
    VALUES (1, 0, 0, 0, 0.75, '', '');
    """

    try:
        with get_db_connection(db_path) as conn:
            conn.execute(create_detections_query)
            conn.execute(create_settings_query)
            conn.execute(seed_settings_query)
            conn.commit()
        logger.info("Database schema initialized and seeded successfully.")
    except Exception as e:
        logger.critical(f"Failed to initialize SQLite database schema: {e}", exc_info=True)
        raise e
    migrate_v3(db_path)
