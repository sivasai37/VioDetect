import os

class Config:
    # Server Configurations
    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', 5000))
    DEBUG = os.environ.get('FLASK_DEBUG', 'true').lower() in ('true', '1', 't')

    # Path Configurations
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'model', 'best_cnn_model.h5')
    DB_PATH = os.environ.get('VIODETECT_DB_PATH', os.path.join(BASE_DIR, 'database.db'))

    # v3 app (Phase 7): uploads go to D: (never C:), one GPU job at a time
    UPLOAD_DIR = os.environ.get('VIODETECT_UPLOAD_DIR', r'D:\kiran\.tmp\uploads')
    MAX_UPLOAD_MB = int(os.environ.get('VIODETECT_MAX_UPLOAD_MB', 500))
    V3_DEVICE = os.environ.get('VIODETECT_DEVICE', 'cuda')
    # Phase 8.5: unload accurate mode (832 MB on the 2 GB MX450) after this many idle minutes; 0 = never
    ACCURATE_IDLE_MIN = float(os.environ.get('VIODETECT_ACCURATE_IDLE_MIN', 10))
    # Set VIODETECT_ALERTS=0 to run without sending email/Telegram alerts (e.g. tests on real videos)
    ALERTS_ENABLED = os.environ.get('VIODETECT_ALERTS', '1').lower() in ('1', 'true', 'yes')
    ALERT_COOLDOWN_S = float(os.environ.get('VIODETECT_ALERT_COOLDOWN_S', 60))   # per source
    LIVE_TICK_LOG = os.environ.get('VIODETECT_LIVE_TICK_LOG', '')   # 9.5: JSONL of live ticks (numbers only); '' = off
    # Peak-segment snapshots (alerts + UI); kept on D: next to the database, git-ignored
    SNAPSHOT_DIR = os.environ.get('VIODETECT_SNAPSHOT_DIR', os.path.join(BASE_DIR, 'snapshots'))

    # Inference Settings
    NUM_CLASSES = 14
    IMAGE_SIZE = (224, 224)
    VIDEO_EXTRACTED_FRAMES = 30

    # Decision Refinement Settings
    NORMAL_VIDEO_THRESHOLD_VIDEO = 0.35
    NORMAL_VIDEO_THRESHOLD_FRAME = 0.45
    LIVE_SMOOTHING_HISTORY_LIMIT = 10

    # SMTP Notification Settings
    SMTP_SERVER = os.environ.get('SMTP_SERVER', 'smtp.gmail.com')
    SMTP_PORT = int(os.environ.get('SMTP_PORT', 587))
    SMTP_USERNAME = os.environ.get('SMTP_USERNAME', '')
    SMTP_PASSWORD = os.environ.get('SMTP_PASSWORD', '')

    # Telegram Notification Settings
    TELEGRAM_BOT_TOKEN = os.environ.get('TELEGRAM_BOT_TOKEN', '')
