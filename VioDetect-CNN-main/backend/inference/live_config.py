"""
live_config.py  (Phase 9.2)
===========================
The live flag threshold is its own value (decision 2026-12-08): 16-s windows shift p upward compared with whole
videos (9.1: 4 of 6 normal windows above the fast threshold), so the fast threshold may not suit live.

``inference/live_threshold.json``: {"threshold": null | float, "fitted": bool, ...}. Until step 9.4b fits it on
validation windows, ``threshold`` is null and the fast-mode threshold is used, reported as **not yet fitted**.
"""
import json
from pathlib import Path
from typing import Any, Dict, Optional

LIVE_THRESHOLD_FILE = Path(__file__).with_name("live_threshold.json")


def live_threshold(fast_threshold: float, path: Optional[Path] = None) -> Dict[str, Any]:
    """{"threshold", "fitted", "source"}: the live value if fitted, else the fast threshold."""
    try:
        cfg = json.loads((path or LIVE_THRESHOLD_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    thr = cfg.get("threshold")
    if cfg.get("fitted") and isinstance(thr, (int, float)) and 0.0 < float(thr) < 1.0:
        return {"threshold": float(thr), "fitted": True, "source": "live windows (validation)"}
    return {"threshold": float(fast_threshold), "fitted": False,
            "source": "fast-mode threshold (whole videos); live threshold not yet fitted"}
