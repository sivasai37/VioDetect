import sqlite3
from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

def get_db_connection() -> sqlite3.Connection:
    """
    Creates and returns a connection to the SQLite database.
    Sets row_factory to sqlite3.Row for dictionary-like results.
    """
    conn = sqlite3.connect(Config.DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db() -> None:
    """
    Initializes the database schema if tables do not exist.
    """
    logger.info(f"Initializing database at: {Config.DB_PATH}")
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
        with get_db_connection() as conn:
            conn.execute(create_detections_query)
            conn.execute(create_settings_query)
            conn.execute(seed_settings_query)
            conn.commit()
        logger.info("Database schema initialized and seeded successfully.")
    except Exception as e:
        logger.critical(f"Failed to initialize SQLite database schema: {e}", exc_info=True)
        raise e
