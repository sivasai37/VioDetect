"""
bundles.py
==========
A *model bundle* is everything the app needs to turn cached-format features into an answer, copied out of
a finished training run so the app never reads ``training/v3/runs/`` at serving time::

    backend/model/v3/<mode>/
        manifest.json          what it is: source run + git commit, backbone id/revision (feature contract),
                               segments, temperature, thresholds, sha256 of every file
        members/member<i>.pt   the ensemble members' best.pt (copied unchanged)
        text_embeddings.pt     only for text-initialised heads (t2)

Bundles are build artefacts (git-ignored); ``make_bundles.py`` rebuilds them. The modes are fixed by the
decisions of 2026-12-06 (docs/v3_phase7_plan.md): fast = t2 at 16 segments, top-3 only; accurate = q2 at
8 segments, operating point 0.80.
"""

import hashlib
import json
from pathlib import Path
from typing import Dict, Optional

BACKEND = Path(__file__).resolve().parents[1]
BUNDLE_ROOT = BACKEND / "model" / "v3"
BUNDLE_FORMAT = 1

MODES: Dict[str, dict] = {
    "fast": {"run": "app_fast_t2_siglip", "split": "final", "segments": 16,
             "calibration": "calibration.json", "operating_point": None,          # top-3 only (Phase 5 e)
             "reference_predictions": "predictions_16seg.csv",
             "binary_target": "0.95"},                     # chosen on validation (Phase 7.3)
    "accurate": {"run": "app_q2_mil_so400m", "split": "final", "segments": 8,
                 "calibration": "calibration_8seg.json", "operating_point": "0.80",
                 "reference_predictions": "predictions_8seg.csv",
                 "binary_target": "0.95"},
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def subsample_index(T: int, k: int) -> list:
    """Same rule as training (train_head.subsample_index): the cached segments nearest to k equal centres."""
    if not 1 <= k <= T:
        raise ValueError(f"segments {k} must be in 1..{T}")
    return [min(T - 1, int((i + 0.5) * T / k)) for i in range(k)]


def bundle_dir(mode: str, root: Optional[Path] = None) -> Path:
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}; choose from {list(MODES)}")
    return Path(root or BUNDLE_ROOT) / mode


def read_manifest(path: Path, verify: bool = True) -> dict:
    """Read ``manifest.json`` and (by default) check every listed file's sha256."""
    path = Path(path)
    man = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if man.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"{path}: bundle format {man.get('format')} != {BUNDLE_FORMAT}; rebuild with make_bundles.py")
    if verify:
        for rel, digest in man["files"].items():
            if sha256_file(path / rel) != digest:
                raise ValueError(f"{path / rel}: sha256 mismatch -- bundle is corrupt or was edited; rebuild it")
    return man
