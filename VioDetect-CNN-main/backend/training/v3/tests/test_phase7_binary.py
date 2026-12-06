"""Phase 7.3: violent / non-violent threshold, fitted on validation, as stored in the bundles."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from inference.bundles import MODES, bundle_dir, read_manifest  # noqa: E402
from inference.fit_binary import NORMAL, p_anomalous, point, threshold_for_recall  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402
from utils.constants import CLASS_NAMES  # noqa: E402


def test_threshold_for_recall_is_highest_meeting_target():
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    pos = np.array([1, 1, 0, 1, 1, 0, 1, 1, 1, 1], dtype=bool)        # 8 positives
    t = threshold_for_recall(score, pos, 0.75)                          # need 6 of 8
    assert t == 0.2 and point(score, pos, t)["recall"] == 0.75
    assert point(score, pos, t + 1e-9)["recall"] < 0.75                  # any higher threshold misses the target
    assert point(score, pos, t)["false_alarm_rate"] == 1.0              # both normals (0.7, 0.4) are above 0.2


@pytest.mark.parametrize("mode", list(MODES))
def test_bundle_threshold_matches_validation_fit_and_test_report(mode):
    spec = MODES[mode]
    src = V3_DIR / "runs" / spec["run"] / spec["split"]
    if not (bundle_dir(mode) / "manifest.json").exists():
        pytest.skip("bundle not built")
    man = read_manifest(bundle_dir(mode))
    res = json.loads((src / f"binary_{man['segments']}seg.json").read_text(encoding="utf-8"))
    vp = res["val"]["points"][spec["binary_target"]]
    assert man["binary_threshold"] == vp["threshold"]
    assert vp["recall"] >= float(spec["binary_target"])
    assert res["chosen"] == spec["binary_target"]
    with open(src / spec["reference_predictions"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([CLASS_NAMES.index(r["true"]) for r in rows])
    probs = np.array([[float(r[f"p_{c}"]) for c in CLASS_NAMES] for r in rows])
    got = point(p_anomalous(probs, man["temperature"]), y != NORMAL, man["binary_threshold"], y)
    assert got == res["test"]["point"]
