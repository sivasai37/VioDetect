"""
env.py
======
Shared environment setup for all VioDetect v3 scripts.

Call ``setup_env()`` BEFORE importing torch / transformers / huggingface_hub /
tempfile users, so every cache and temp file lands on D: (never C:).
The root can be overridden with the VIODETECT_CACHE_ROOT environment variable.
"""

import logging
import os
import random
import sys
from pathlib import Path

V3_DIR = Path(__file__).resolve().parent.parent          # backend/training/v3
BACKEND_DIR = V3_DIR.parent.parent                        # backend/
DATA_DIR = V3_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
SPLITS_DIR = DATA_DIR / "splits"
LOGS_DIR = V3_DIR / "logs"

DEFAULT_CACHE_ROOT = r"D:\kiran\.cache"
DEFAULT_TMP_DIR = r"D:\kiran\.tmp"

SEED = 42


def setup_env() -> None:
    """Point HF / Torch / pip caches and the temp dir at D:."""
    cache_root = Path(os.environ.get("VIODETECT_CACHE_ROOT", DEFAULT_CACHE_ROOT))
    tmp_dir = Path(os.environ.get("VIODETECT_TMP_DIR", DEFAULT_TMP_DIR))

    defaults = {
        "HF_HOME": cache_root / "huggingface",
        "TORCH_HOME": cache_root / "torch",
        "PIP_CACHE_DIR": cache_root / "pip",
        "MPLCONFIGDIR": cache_root / "matplotlib",
        "TMP": tmp_dir,
        "TEMP": tmp_dir,
        "TMPDIR": tmp_dir,
    }
    for key, path in defaults.items():
        os.environ.setdefault(key, str(path))
        Path(os.environ[key]).mkdir(parents=True, exist_ok=True)

    # tempfile caches its directory on first use; reset in case it was already touched.
    import tempfile
    tempfile.tempdir = None


def seed_everything(seed: int = SEED) -> None:
    """Fix Python / NumPy (and Torch, if installed) random seeds."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Logger that writes to stdout and, optionally, to a file under logs/."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(fmt)
    logger.addHandler(stream)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger
