"""Phase 7.1: the app's model bundles reproduce the training runs exactly.

Needs the built bundles (``python -m inference.make_bundles``), the run folders and the cached features;
skipped when they are absent. CPU only (never competes with a GPU job).
"""
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from inference.bundles import MODES, bundle_dir  # noqa: E402
from inference.heads import HeadEnsemble  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402
from training.v3.head import train_head as th  # noqa: E402
from training.v3.head.calibrate import apply_temperature, decide, evaluate  # noqa: E402
from training.v3.head.eval_segments import load_members  # noqa: E402
from training.v3.head.features import BACKBONE_DIRS  # noqa: E402
from utils.constants import CLASS_NAMES  # noqa: E402

CSV_TOL = 6e-5      # reference CSVs store probabilities with 4 decimals (rounding error <= 5e-5)


def _need(mode):
    spec = MODES[mode]
    src = V3_DIR / "runs" / spec["run"] / spec["split"]
    if not (bundle_dir(mode) / "manifest.json").exists() or not (src / spec["reference_predictions"]).exists():
        pytest.skip(f"bundle or run folder for {mode} not present")
    return spec, src


def _features(ids, backbones):
    xs = []
    for vid in ids:
        parts = [torch.load(V3_DIR / "features" / BACKBONE_DIRS[b] / f"{vid}.pt", map_location="cpu",
                            weights_only=True)["emb"].float() for b in backbones]
        xs.append(torch.cat(parts, -1))
    return torch.stack(xs)


def _reference(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [r["video_id"] for r in rows]
    y = np.array([CLASS_NAMES.index(r["true"]) for r in rows])
    p = np.array([[float(r[f"p_{c}"]) for c in CLASS_NAMES] for r in rows])
    anom = np.array([float(r["anomaly_topk"]) for r in rows])
    return ids, y, p, anom


@pytest.fixture(scope="module", params=list(MODES))
def case(request):
    mode = request.param
    spec, src = _need(mode)
    ens = HeadEnsemble.for_mode(mode)
    ids, y, p_ref, anom_ref = _reference(src / spec["reference_predictions"])
    split_ids = json.loads((src / "split.json").read_text(encoding="utf-8"))["test"]
    assert sorted(ids) == sorted(split_ids)
    x = _features(ids, ens.manifest["backbones"])
    return {"mode": mode, "spec": spec, "src": src, "ens": ens, "ids": ids, "y": y, "p_ref": p_ref,
            "anom_ref": anom_ref, "x": x, "pred": ens.predict(x)}


def test_bundle_reproduces_reference_predictions(case):
    """Same probabilities as the run's predictions_<k>seg.csv (Anomaly_Test, 290 videos) up to CSV rounding."""
    p, p_ref = case["pred"]["probs"], case["p_ref"]
    assert p.shape == p_ref.shape == (290, len(CLASS_NAMES))
    assert np.abs(p - p_ref).max() <= CSV_TOL
    assert np.abs(case["pred"]["anomaly"] - case["anom_ref"]).max() <= CSV_TOL
    clear = np.sort(p_ref, 1)[:, -1] - np.sort(p_ref, 1)[:, -2] > 2 * CSV_TOL     # no near-tie in the CSV
    assert (p.argmax(1) == p_ref.argmax(1))[clear].all()


def test_bundle_matches_training_code_path(case):
    """Bit-level check against train_head.predict on the run folder's own checkpoints (same features)."""
    members = load_members(case["src"], torch.device("cpu"))
    xs = case["x"][:, th.subsample_index(case["x"].shape[1], case["ens"].manifest["segments"])]
    preds = [th.predict(m, xs, ck["config"], torch.device("cpu")) for m, ck in members]
    ref = {n: np.mean([q[n] for q in preds], axis=0) for n in ("probs", "anomaly", "seg_anomaly", "attention")}
    for n, v in ref.items():
        assert np.abs(case["pred"][n] - v).max() <= 1e-6, n


def test_bundle_calibration_matches_report(case):
    """Temperature + thresholds copied into the bundle reproduce the calibration report's test block."""
    man = case["ens"].manifest
    cal = json.loads((case["src"] / case["spec"]["calibration"]).read_text(encoding="utf-8"))
    assert man["temperature"] == cal["temperature"]
    if man["decision"]["kind"] != "three_tier":
        assert man["decision"] == {"kind": "top3_only"}
        return
    op = man["decision"]["operating_point"]
    assert man["decision"]["thresholds"] == cal["operating_points"][op]["thresholds"]
    got = evaluate(case["y"], apply_temperature(case["p_ref"], man["temperature"]), man["decision"]["thresholds"])
    assert _flat(got) == pytest.approx(_flat(cal["operating_points"][op]["test"]), nan_ok=True)


def _flat(d, prefix=""):
    """Nested dict -> {"a.b": value}; None kept as nan so approx can compare it."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = float("nan") if v is None else v
    return out


def test_answer_matches_offline_decision(case):
    """answer() gives the same tier/label as calibrate.decide on the same calibrated probabilities."""
    ens, pred = case["ens"], case["pred"]
    p_cal = ens.calibrated(pred["probs"])
    th_ = ens.manifest["decision"].get("thresholds")
    offline = decide(p_cal, th_) if th_ else None
    for i in range(len(case["ids"])):
        a = ens.answer(pred, i)
        assert [t["class"] for t in a["top3"]] == [CLASS_NAMES[c] for c in np.argsort(-p_cal[i])[:3]]
        assert sum(a["groups"].values()) == pytest.approx(1.0)
        assert len(a["timeline"]) == ens.manifest["segments"]
        if offline is None:
            assert a["decision"]["tier"] == "top3_only" and a["decision"]["label"] is None
        else:
            assert (a["decision"]["tier"], a["decision"]["label"]) == (offline[i]["tier"], offline[i]["answer"])
        thr = ens.manifest["binary_threshold"]         # Phase 7.3 (validation)
        assert a["binary"]["p_anomalous"] == pytest.approx(1 - p_cal[i, ens.normal_index])
        assert a["binary"]["violent"] == (a["binary"]["p_anomalous"] >= thr)


def test_timeline_uses_segment_times(case):
    ens = case["ens"]
    vid = case["ids"][0]
    meta = torch.load(V3_DIR / "features" / BACKBONE_DIRS[ens.manifest["backbones"][0]] / f"{vid}.pt",
                      map_location="cpu", weights_only=True)
    a = ens.answer(case["pred"], 0, segment_bounds=meta["segment_bounds"].tolist(), fps=float(meta["fps"]))
    starts = [r["t_start"] for r in a["timeline"]]
    assert starts == sorted(starts) and all(r["t_end"] > r["t_start"] for r in a["timeline"])
    assert a["peak"]["score"] == max(r["score"] for r in a["timeline"])


def test_tampered_bundle_is_rejected(tmp_path):
    _need("fast")
    dst = tmp_path / "fast"
    shutil.copytree(bundle_dir("fast"), dst)
    with open(dst / "members" / "member0.pt", "ab") as f:
        f.write(b"\0")
    with pytest.raises(ValueError, match="sha256"):
        HeadEnsemble(dst)
