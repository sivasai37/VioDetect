"""Keep pytest's tmp_path, caches and temp files on D: (never C:)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import setup_env  # noqa: E402

setup_env()
