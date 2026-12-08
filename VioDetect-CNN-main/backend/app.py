"""
VioDetect backend (v3, Phase 7.5). Run with the v3 environment, from backend/::

    venv-v3\\Scripts\\python app.py

The v3 models (PyTorch) replace the old TensorFlow CNN in the request path; TensorFlow is not imported.
Fast mode is loaded at start-up, accurate mode on its first use. One analysis runs at a time (job queue).
"""

import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND))

from training.v3.common.env import setup_env  # noqa: E402

setup_env()                    # HF / torch caches and temp files on D:

from flask import Flask, jsonify  # noqa: E402
from flask_cors import CORS  # noqa: E402

from config import Config  # noqa: E402
from routes import init_routes  # noqa: E402
from utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)


def create_app(engine=None, db_path=None, upload_dir=None) -> Flask:
    """
    Application factory. ``engine``: anything with ``process(path, mode, progress)`` and ``status()``;
    default = the real V3Engine (loads fast mode now). Tests pass a fake engine.
    """
    logger.info("Starting VioDetect Sentinel API Server setup (v3)...")
    app = Flask(__name__)
    CORS(app)  # Retains the same wildcard CORS setup as the original app.py
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_UPLOAD_MB * 1024 * 1024

    from database.database import init_db
    init_db(db_path)                       # includes the v3 migration (backup first, idempotent)

    if engine is None:
        from services.v3_engine import V3Engine
        logger.info("Loading v3 fast mode (accurate mode loads on first use)...")
        engine = V3Engine(preload=("fast",))
    from services.job_service import JobQueue
    from services.v3_engine import on_job_done
    queue = JobQueue(engine.process, db_path=db_path, upload_dir=upload_dir, on_done=on_job_done,
                     on_idle=getattr(engine, "unload_idle", None))
    app.extensions["viodetect_v3"] = {"engine": engine, "queue": queue}
    if hasattr(engine, "analyze_live"):           # Phase 9.2: live camera ticks (fast mode only)
        from services.live_service import LiveService
        app.extensions["viodetect_v3"]["live"] = LiveService(engine, queue)
    from services.sim_videos import SIM_VIDEOS        # Phase 9.3: simulated CCTV feed (local Anomaly_Test videos)
    app.extensions["viodetect_v3"]["sim"] = SIM_VIDEOS

    init_routes(app)

    @app.errorhandler(413)
    def too_large(_e):
        return jsonify({"error": f"File too large (limit {Config.MAX_UPLOAD_MB} MB)"}), 413

    logger.info("VioDetect Sentinel API setup complete.")
    return app


if __name__ == '__main__':
    app = create_app()
    logger.info(f"Running backend server on {Config.HOST}:{Config.PORT}...")
    # No reloader: it would start a second process and load the models twice on the GPU.
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG, use_reloader=False, threaded=True)
