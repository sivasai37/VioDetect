import os

class Config:
    # Server Configurations
    HOST = os.environ.get('HOST', '0.0.0.0')
    PORT = int(os.environ.get('PORT', 5000))
    DEBUG = os.environ.get('FLASK_DEBUG', 'true').lower() in ('true', '1', 't')

    # Path Configurations
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_PATH = os.path.join(BASE_DIR, 'model', 'best_cnn_model.h5')
    DB_PATH = os.path.join(BASE_DIR, 'database.db')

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
