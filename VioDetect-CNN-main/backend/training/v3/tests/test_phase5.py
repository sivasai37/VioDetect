"""Phase 5 tests: calibration + three-tier app output (e), group->class head (d)."""

import numpy as np
import pytest
import torch

from utils.constants import CLASS_NAMES


C = len(CLASS_NAMES)


# ---------------------------------------------------------------------------
# (e) calibration and three-tier output
# ---------------------------------------------------------------------------

def _synthetic(n=3000, T_true=2.0, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, C, n)
    logits = rng.normal(size=(n, C))
    logits[np.arange(n), y] += 2.0
    p_true = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(C, p=pi) for pi in p_true])          # labels drawn from the true distribution
    over = np.exp(logits * T_true)
    return y, over / over.sum(1, keepdims=True)                   # model probabilities are overconfident by T_true


def test_temperature_recovers_overconfidence_and_lowers_ece():
    from training.v3.head import calibrate as cal
    y, p = _synthetic()
    T = cal.fit_temperature(y, p)
    assert T == pytest.approx(2.0, rel=0.15)
    assert cal.ece(y, cal.apply_temperature(p, T)) < cal.ece(y, p)


def test_thresholds_meet_target_on_fit_data_and_tiers_partition():
    from training.v3.head import calibrate as cal
    y, p = _synthetic(T_true=1.0)
    th = cal.fit_thresholds(y, p, 0.8, 0.8)
    r = cal.evaluate(y, p, th)
    assert r["precision"]["class"] >= 0.8 - 1e-9
    assert sum(r["coverage"].values()) == pytest.approx(1.0)
    d = cal.decide(p[:50], th)
    assert {x["tier"] for x in d} <= {"class", "group", "uncertain"}
    assert all(len(x["top3"]) == 3 for x in d)
    g = [x for x in d if x["tier"] == "group"]
    assert all(x["answer"] in ("Theft", "Violence", "Fire") or x["answer"] in CLASS_NAMES for x in g)


def test_group_tier_answers_violence_when_mass_is_split():
    from training.v3.head import calibrate as cal
    p = np.full((1, C), 0.01)
    for c, v in (("Fighting", 0.4), ("Assault", 0.35), ("Abuse", 0.12)):
        p[0, CLASS_NAMES.index(c)] = v
    p /= p.sum()
    d = cal.decide(p, {"tau_class": 0.6, "tau_group": 0.7})[0]
    assert d["tier"] == "group" and d["answer"] == "Violence" and d["likely"][:2] == ["Fighting", "Assault"]


# ---------------------------------------------------------------------------
# (d) group -> class head
# ---------------------------------------------------------------------------

def test_hierarchical_output_factorises_into_group_and_within_group():
    from training.v3.head.groups import CLASS_TO_GROUP, GROUP_NAMES
    from training.v3.head.model import build_model
    m = build_model({"type": "mil", "hidden": 16, "hier": True}, 8, C, CLASS_NAMES.index("NormalVideos")).eval()
    out = m(torch.randn(5, 6, 8))
    p = torch.softmax(out["video_logits"], -1)
    assert torch.allclose(p.sum(-1), torch.ones(5), atol=1e-5)
    pg = torch.softmax(out["group_logits"], -1)
    idx = torch.tensor(CLASS_TO_GROUP)
    summed = torch.zeros(5, len(GROUP_NAMES)).index_add(1, idx, p)
    assert torch.allclose(summed, pg, atol=1e-5)                       # class probs sum to the group prob
    arrest = CLASS_NAMES.index("Arrest")                               # singleton group: p(class) = p(group)
    assert torch.allclose(p[:, arrest], pg[:, GROUP_NAMES.index("Arrest")], atol=1e-6)
    v = [CLASS_NAMES.index(c) for c in ("Fighting", "Assault", "Abuse")]
    within = torch.softmax(out["class_logits"][:, v], -1)               # inside Violence: class logits only
    assert torch.allclose(p[:, v] / p[:, v].sum(-1, keepdim=True), within, atol=1e-5)
    assert {"seg_anomaly", "attention", "pooled"} <= set(out)


def test_hierarchical_head_trains_and_reloads(tmp_path):
    from test_phase3 import write_fake_features
    from training.v3.data import ucf_splits
    from training.v3.head import train_head
    from training.v3.head.model import build_model
    root = tmp_path / "f"
    write_fake_features(root, sorted(ucf_splits.load_ar_folds()))
    (tmp_path / "h.yaml").write_text("backbones: [videomae, siglip]\nmodel: {type: mil, hidden: 32, hier: true}\n")
    s = train_head.main(["--config", str(tmp_path / "h.yaml"), "--features-dir", str(root), "--runs-dir",
                         str(tmp_path / "runs"), "--exp-name", "h", "--folds", "1", "--epochs", "30", "--device", "cpu"])
    assert s["test"]["model"]["macro_f1"]["mean"] > 0.6
    ck = torch.load(tmp_path / "runs" / "h" / "fold1" / "best.pt", map_location="cpu", weights_only=True)
    m = build_model(ck["config"]["model"], ck["in_dim"], C, ck["normal_index"])
    m.load_state_dict(ck["state_dict"])
    assert any(k.startswith("group_head.") for k in ck["state_dict"])
