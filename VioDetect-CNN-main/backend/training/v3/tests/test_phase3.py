"""
Tests for v3 Phase 3 (temporal MIL head). Synthetic features only -- no real data needed.

    venv-v3\\Scripts\\python -m pytest training\\v3\\tests -q
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.data import ucf_splits  # noqa: E402
from training.v3.head import features as feats  # noqa: E402
from training.v3.head.metrics import classification_metrics  # noqa: E402
from training.v3.head.model import LinearProbe, TemporalMILHead, masked_topk_mean  # noqa: E402
from training.v3.head.splits import make_split  # noqa: E402

T = 32
NORMAL = CLASS_NAMES.index("NormalVideos")


# ---------------------------------------------------------------------------
# Synthetic feature folder in the exact Phase 2 format
# ---------------------------------------------------------------------------

def write_fake_features(root: Path, ids, dims=None, signal=3.0, with_xclip=True, seed=0):
    """Class signal sits in 8 consecutive segments (anomalies) or everywhere (Normal), like weak MIL labels."""
    dims = dims or {"videomae": 16, "siglip": 8}
    rng = np.random.default_rng(seed)
    centroids = {b: rng.normal(size=(len(CLASS_NAMES), d)) for b, d in dims.items()}
    for vid in ids:
        cls = ucf_splits.class_from_video_id(vid)
        c = CLASS_NAMES.index(cls)
        start = rng.integers(0, T - 8)
        base = {"video_id": vid, "class_name": cls, "collection": "x", "num_frames": 900, "fps": 30.0,
                "stride": 4, "segment_bounds": torch.zeros(T, 2, dtype=torch.int32),
                "clip_idx": torch.zeros(T, 16, dtype=torch.int32), "decode_backend": "fake",
                "extractor_version": "v3.0"}
        for b, d in dims.items():
            x = rng.normal(size=(T, d))
            if c == NORMAL:
                x += signal * 0.5 * centroids[b][c]
            else:
                x[start:start + 8] += signal * centroids[b][c]
            p = root / feats.BACKBONE_DIRS[b] / f"{vid}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({**base, "backbone": b, "model_id": f"fake/{b}", "model_revision": "0",
                        "emb": torch.tensor(x, dtype=torch.float16)}, p)
        if with_xclip:
            p = root / feats.BACKBONE_DIRS["xclip"] / f"{vid}.pt"
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save({**base, "seg_logits": torch.randn(T, len(CLASS_NAMES)),
                        "video_logits": torch.randn(len(CLASS_NAMES))}, p)


@pytest.fixture(scope="module")
def ar_feature_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("features")
    ids = sorted(ucf_splits.load_ar_folds())
    write_fake_features(root, ids)
    return root, ids


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def test_mil_head_shapes_and_variable_length():
    m = TemporalMILHead(24, len(CLASS_NAMES)).eval()
    for t in (32, 7, 1):
        o = m(torch.randn(3, t, 24))
        assert o["video_logits"].shape == (3, 14)
        assert o["seg_logits"].shape == (3, t, 14)
        assert o["seg_anomaly"].shape == (3, t)
        assert torch.allclose(o["attention"].sum(1), torch.ones(3), atol=1e-5)


def test_masked_segments_have_no_influence():
    torch.manual_seed(0)
    m = TemporalMILHead(24, len(CLASS_NAMES)).eval()
    x = torch.randn(2, T, 24)
    mask = torch.rand(2, T) > 0.4
    mask[:, 0] = True
    x2 = x.clone()
    x2[~mask] = torch.randn(int((~mask).sum()), 24) * 100
    o1, o2 = m(x, mask), m(x2, mask)
    assert torch.allclose(o1["video_logits"], o2["video_logits"], atol=1e-4)
    assert float(o1["attention"][~mask].abs().max()) < 1e-6


def test_masked_topk_mean():
    s = torch.tensor([[1.0, 5.0, 3.0, 9.0], [2.0, 8.0, 7.0, 0.0]])
    mask = torch.tensor([[True, True, True, False], [True, False, False, False]])
    out = masked_topk_mean(s, mask, k=2)
    assert torch.allclose(out, torch.tensor([4.0, 2.0]))   # row 2 has only one valid segment


def test_linear_probe_anomaly_is_not_normal_log_odds():
    m = LinearProbe(10, len(CLASS_NAMES), normal_index=NORMAL).eval()
    o = m(torch.randn(2, 5, 10))
    p_not_normal = 1 - torch.softmax(o["seg_logits"], -1)[..., NORMAL]
    assert torch.allclose(torch.sigmoid(o["seg_anomaly"]), p_not_normal, atol=1e-5)


def test_augment_keeps_shapes_and_min_segments():
    from training.v3.head.train_head import augment
    gen = torch.Generator().manual_seed(0)
    x = torch.arange(T, dtype=torch.float32)[None, :, None].repeat(64, 1, 4)
    xa, mask = augment(x, {"crop_min": 0.5, "seg_drop": 0.9, "noise": 0.0}, torch.ones(4), 3, gen)
    assert xa.shape == x.shape and mask.shape == (64, T)
    assert (mask.sum(1) >= 3).all()
    assert (xa[..., 0] >= 0).all() and (xa[..., 0] <= T - 1).all()
    assert (torch.diff(xa[..., 0], dim=1) >= 0).all()            # crop keeps temporal order
    span = xa[..., 0].max(1).values - xa[..., 0].min(1).values
    assert (span >= T // 2 - 1).all()                           # at least crop_min of the video


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def test_metrics_perfect_and_binary():
    y = np.array([0, 1, NORMAL, 2, NORMAL])
    probs = np.eye(len(CLASS_NAMES))[y] * 0.9 + 0.1 / len(CLASS_NAMES)
    m = classification_metrics(y, probs, CLASS_NAMES, NORMAL)
    assert m["accuracy"] == 1.0 and m["macro_f1"] == 1.0
    assert m["binary"]["roc_auc"] == 1.0 and m["binary"]["n_violent"] == 3
    assert np.trace(np.array(m["confusion_matrix"])) == len(y)


# ---------------------------------------------------------------------------
# Features + splits
# ---------------------------------------------------------------------------

def test_feature_bank_loads_and_concatenates(ar_feature_dir):
    root, ids = ar_feature_dir
    bank = feats.load_feature_bank(root, ["videomae", "siglip"], log=lambda *_: None)
    assert bank.x.shape == (len(ids), T, 24) and bank.x.dtype == torch.float32
    assert bank.dims == {"videomae": 16, "siglip": 8}
    assert bank.models["videomae"]["model_id"] == "fake/videomae"
    assert bank.xclip_logits.shape == (len(ids), 14)
    i = bank.video_ids.index("event_normal__Normal_Videos_015_x264") if bank.has(
        "event_normal__Normal_Videos_015_x264") else None
    if i is not None:
        assert int(bank.labels[i]) == NORMAL


def test_feature_bank_skips_videos_missing_a_backbone(tmp_path):
    write_fake_features(tmp_path, ["Abuse001_x264", "Arson001_x264"], with_xclip=False)
    (tmp_path / feats.BACKBONE_DIRS["siglip"] / "Arson001_x264.pt").unlink()
    msgs = []
    bank = feats.load_feature_bank(tmp_path, ["videomae", "siglip"], with_xclip=False, log=msgs.append)
    assert bank.video_ids == ["Abuse001_x264"]
    assert any("lack some backbone" in m for m in msgs)


def test_ar_split_is_disjoint_and_stratified(ar_feature_dir):
    root, _ = ar_feature_dir
    bank = feats.load_feature_bank(root, ["videomae"], log=lambda *_: None)
    for fold in ucf_splits.AR_FOLDS:
        s = make_split(bank, "ar", fold, val_frac=0.15, seed=42)
        assert len(s["test"]) == 14 * 12 and s["missing"] == {"train": 0, "test": 0}
        assert not set(s["train"]) & set(s["val"]) and not set(s["test"]) & (set(s["train"]) | set(s["val"]))
        val_classes = bank.labels[bank.indices(s["val"])].unique()
        assert len(val_classes) == 14
    s2 = make_split(bank, "ar", 1, val_frac=0.15, seed=42)
    assert s2["val"] == make_split(bank, "ar", 1, val_frac=0.15, seed=42)["val"]  # deterministic


# ---------------------------------------------------------------------------
# End-to-end
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model_type", ["mil", "linear"])
def test_train_head_end_to_end(ar_feature_dir, tmp_path, model_type):
    from training.v3.head import train_head
    root, _ = ar_feature_dir
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(f"backbones: [videomae]\nmodel: {{type: {model_type}}}\n"
                        f"train: {{patience: 10, mil_weight: {0.5 if model_type == 'mil' else 0.0}}}\n")
    summary = train_head.main(["--config", str(cfg_path), "--features-dir", str(root), "--runs-dir",
                               str(tmp_path / "runs"), "--exp-name", "e2e", "--folds", "1", "--epochs", "40",
                               "--device", "cpu"])
    fold_dir = tmp_path / "runs" / "e2e" / "fold1"
    for f in ("split.json", "history.jsonl", "curves.png", "best.pt", "test_metrics.json", "predictions.csv"):
        assert (fold_dir / f).exists(), f
    assert (tmp_path / "runs" / "e2e" / "summary.md").exists()
    # Synthetic classes are separable: the head must learn them (random = 1/14).
    assert summary["test"]["model"]["macro_f1"]["mean"] > 0.7
    metrics = json.loads((fold_dir / "test_metrics.json").read_text())
    assert "xclip_zeroshot" in metrics["test"]
    ckpt = torch.load(fold_dir / "best.pt", map_location="cpu", weights_only=True)
    assert ckpt["class_names"] == CLASS_NAMES and ckpt["in_dim"] == 16 and ckpt["backbones"] == ["videomae"]
    # Run folders are never silently overwritten.
    with pytest.raises(SystemExit):
        train_head.main(["--config", str(cfg_path), "--features-dir", str(root), "--runs-dir",
                         str(tmp_path / "runs"), "--exp-name", "e2e", "--folds", "1", "--epochs", "1"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_train_head_runs_on_cuda(ar_feature_dir, tmp_path):
    """Augmentation runs on CPU tensors; every training input must still reach the GPU."""
    from training.v3.head import train_head
    root, _ = ar_feature_dir
    summary = train_head.main(["--features-dir", str(root), "--runs-dir", str(tmp_path / "runs"),
                               "--exp-name", "cuda", "--folds", "1", "--epochs", "2", "--device", "cuda"])
    assert summary["test"]["model"]["accuracy"]["n"] == 1


# ---------------------------------------------------------------------------
# Duplicates, frame-level AUC, ensemble / checkpoint averaging
# ---------------------------------------------------------------------------

def test_purge_leaks_drops_test_copies_and_collapses_train_copies():
    from training.v3.data.duplicates import purge_leaks
    groups = [["a1", "t1"], ["b1", "b2"], ["c1", "c2", "t2"]]
    r = purge_leaks(["a1", "b1", "b2", "c1", "c2", "x"], ["t1", "t2"], groups)
    assert r["keep"] == ["b1", "x"]
    assert sorted(r["dropped_test_duplicate"]) == ["a1", "c1", "c2"]
    assert r["dropped_train_duplicate"] == ["b2"]


def test_frame_level_auc_maps_segments_to_frames():
    from training.v3.head.metrics import frame_level_auc
    # 2 videos x 4 segments; video 0 anomalous in frames 50..99 (segments 2,3 of 100 frames)
    seg = np.array([[0.1, 0.2, 0.9, 0.8], [0.1, 0.1, 0.2, 0.1]])
    r = frame_level_auc(seg, [100, 40], [[[50, 99]], []])
    assert r["frame_auc"] == 1.0 and r["n_frames"] == 140 and r["n_anomalous_frames"] == 50
    r2 = frame_level_auc(seg[:, ::-1], [100, 40], [[[50, 99]], []])
    assert r2["frame_auc"] < 0.5


def test_ensemble_split_members_cover_pool_once(ar_feature_dir):
    root, _ = ar_feature_dir
    bank = feats.load_feature_bank(root, ["videomae"], log=lambda *_: None)
    s = make_split(bank, "ar", 1, seed=42, ensemble_k=4)
    assert len(s["members"]) == 4
    vals = [v for _, va in s["members"] for v in va]
    assert sorted(vals) == sorted(s["train"]) and len(vals) == len(set(vals))     # OOF covers the pool once
    for tr, va in s["members"]:
        assert not set(tr) & set(va) and not set(tr) & set(s["test"])


def test_train_head_ensemble_and_checkpoint_averaging(ar_feature_dir, tmp_path):
    from training.v3.head import train_head
    root, _ = ar_feature_dir
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("backbones: [videomae]\nmodel: {type: mil, hidden: 32}\n"
                        "train: {ensemble_k: 2, avg_top_k: 3, select: val_loss, patience: 5}\n")
    summary = train_head.main(["--config", str(cfg_path), "--features-dir", str(root), "--runs-dir",
                               str(tmp_path / "runs"), "--exp-name", "ens", "--folds", "1", "--epochs", "12",
                               "--device", "cpu"])
    fold = tmp_path / "runs" / "ens" / "fold1"
    assert (fold / "member0" / "best.pt").exists() and (fold / "member1" / "best.pt").exists()
    assert (fold / "ensemble.json").exists() and (tmp_path / "runs" / "ens" / "confusion_matrix.png").exists()
    m = json.loads((fold / "test_metrics.json").read_text())
    assert m["n_members"] == 2 and all(len(r["selected_epochs"]) == 3 for r in m["members"])
    assert summary["val"]["macro_f1"]["n"] == 1 and set(summary["per_class_f1"]) == set(CLASS_NAMES)
