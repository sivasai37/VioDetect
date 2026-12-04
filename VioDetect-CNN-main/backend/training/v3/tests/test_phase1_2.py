"""
Tests for v3 Phase 1 (splits) and Phase 2 (clip sampling / backbone contract).

Run from backend/ inside venv-v3::

    venv-v3\\Scripts\\python -m pytest training\\v3\\tests -q
"""

import sys
from pathlib import Path

import numpy as np
import pytest

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(BACKEND / "training" / "v3" / "extract"))

import clip_sampling as cs  # noqa: E402
from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.data import ucf_splits  # noqa: E402


@pytest.mark.parametrize("n,fps", [(1, 30), (5, 30), (40, 30), (1000, 30), (500_000, 30), (300, 15), (3000, 25), (900, 0)])
def test_clip_indices_shape_and_range(n, fps):
    s = cs.all_needed_indices(n, fps)
    assert s["clip_idx"].shape == (cs.NUM_SEGMENTS, cs.CLIP_LEN)
    assert s["clip_idx"].min() >= 0 and s["clip_idx"].max() < n
    assert np.all(np.diff(s["clip_idx"], axis=1) >= 0)                     # time-ordered inside a clip
    assert np.all(np.diff(s["clip_idx"][:, 0]) >= 0)                        # segments in order
    pos = np.searchsorted(s["unique"], s["clip_idx"])
    assert np.array_equal(s["unique"][pos], s["clip_idx"])                   # every needed frame is decoded


def test_clip_covers_about_two_seconds_at_common_fps():
    for fps in (25, 30):
        s = cs.segment_clip_indices(10_000, fps)
        span = (s["clip_idx"][10, -1] - s["clip_idx"][10, 0]) / fps
        assert 1.6 <= span <= 2.2


def test_backbone_class_names_match_backend():
    sys.modules.pop("backbones", None)
    torch = pytest.importorskip("torch")  # noqa: F841
    import backbones
    assert backbones.CLASS_NAMES == CLASS_NAMES
    assert list(backbones.CLASS_PROMPTS) == CLASS_NAMES


def test_split_entry_parsing():
    assert ucf_splits.parse_split_entry("Abuse/Abuse013_x264.mp4") == ("Abuse013_x264", "Abuse", "anomaly")
    assert ucf_splits.parse_split_entry("Normal_Videos_event/Normal_Videos_015_x264.mp4") == (
        "event_normal__Normal_Videos_015_x264", "NormalVideos", "event_normal")
    assert ucf_splits.parse_split_entry("Testing_Normal_Videos_Anomaly/Normal_Videos_003_x264.mp4")[0] == \
        "test_normal__Normal_Videos_003_x264"
    with pytest.raises(ValueError):
        ucf_splits.parse_split_entry("Dancing/Dance001.mp4")


def test_official_splits_are_consistent():
    an = ucf_splits.load_anomaly_split()
    assert sum(v == "test" for v in an.values()) == 290
    assert sum(v == "train" for v in an.values()) == 1610
    assert all(not v for v in ucf_splits.ar_fold_conflicts().values())     # no train/test overlap within a fold
    folds = ucf_splits.load_ar_folds()
    for k in ucf_splits.AR_FOLDS:
        tests = [vid for vid, f in folds.items() if f.get(k) == "test"]
        assert len(tests) == 14 * 12
