"""Phase 4 tests: text-initialised heads, SigLIP zero-shot parity, training with a pull-back."""
import json

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from utils.constants import CLASS_NAMES
from training.v3.head import text_prompts
from training.v3.head.model import TextInitLinear, TextInitMIL, build_model

from test_phase3 import NORMAL, T, write_fake_features  # noqa: F401  (fixtures live there)
from training.v3.data import ucf_splits

C = len(CLASS_NAMES)


def fake_text(d=8, seed=1):
    g = torch.Generator().manual_seed(seed)
    return {"text_emb": F.normalize(torch.randn(C, d, generator=g), dim=-1), "logit_scale": float(np.log(100.0)),
            "logit_bias": -10.0}


def zero_shot_logits(x, text):
    z = F.normalize(F.normalize(x, dim=-1).mean(1), dim=-1)
    return np.exp(text["logit_scale"]) * z @ text["text_emb"].T


def test_prompt_set_covers_every_class():
    assert set(text_prompts.DESCRIPTIONS) == set(CLASS_NAMES)
    assert all(len(text_prompts.prompts_for(c)) == 9 for c in CLASS_NAMES)


def test_text_linear_starts_as_siglip_zero_shot():
    text = fake_text()
    m = TextInitLinear(in_dim=8, num_classes=C, normal_index=NORMAL, layout=[("siglip", 8)], text=text).eval()
    x = torch.randn(4, T, 8)
    assert torch.allclose(m(x)["video_logits"], zero_shot_logits(x, text), atol=1e-4)
    assert float(m.extra_loss()) == 0.0


def test_text_mil_starts_as_attention_weighted_zero_shot_and_uses_siglip_slice():
    text = fake_text()
    layout = [("videomae", 16), ("siglip", 8)]
    m = TextInitMIL(in_dim=24, num_classes=C, normal_index=NORMAL, layout=layout, text=text, hidden=32).eval()
    x = torch.randn(3, T, 24)
    out = m(x)
    z = F.normalize(x[..., 16:], dim=-1)
    pooled = F.normalize(torch.einsum("bt,btd->bd", out["attention"], z), dim=-1)
    expect = np.exp(text["logit_scale"]) * pooled @ text["text_emb"].T
    assert torch.allclose(out["video_logits"], expect, atol=1e-4)
    assert out["seg_logits"].shape == (3, T, C) and out["seg_anomaly"].shape == (3, T)


def test_text_head_rejects_wrong_layout():
    with pytest.raises(ValueError):
        TextInitLinear(in_dim=8, num_classes=C, normal_index=NORMAL, layout=[("videomae", 8)], text=fake_text())
    with pytest.raises(ValueError):
        TextInitLinear(in_dim=16, num_classes=C, normal_index=NORMAL, layout=[("siglip", 16)], text=fake_text())


def test_random_init_differs_and_pullback_grows_with_delta():
    text = fake_text()
    m = TextInitLinear(in_dim=8, num_classes=C, normal_index=NORMAL, layout=[("siglip", 8)], text=text,
                       init="random", pullback=2.0)
    assert not torch.allclose(m.cls.w0, text["text_emb"])
    with torch.no_grad():
        m.cls.delta.fill_(0.5)
    assert float(m.extra_loss()) == pytest.approx(2.0 * 0.25 * C * 8)


def test_text_mil_trains_end_to_end_and_reloads(ar_feature_dir, tmp_path, monkeypatch):
    """Text-MIL on VideoMAE+SigLIP learns the synthetic classes; the checkpoint reloads into a fresh model."""
    from training.v3.head import train_head
    root, ids = ar_feature_dir
    monkeypatch.setattr(text_prompts, "load_text_embeddings", lambda _d: fake_text(8))
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("backbones: [videomae, siglip]\n"
                        "model: {type: text_mil, text_backbone: siglip, pullback: 1.0, hidden: 32}\n"
                        "train: {patience: 10}\n")
    summary = train_head.main(["--config", str(cfg_path), "--features-dir", str(root), "--runs-dir",
                               str(tmp_path / "runs"), "--exp-name", "t", "--folds", "1", "--epochs", "40",
                               "--device", "cpu"])
    assert summary["test"]["model"]["macro_f1"]["mean"] > 0.7
    ckpt = torch.load(tmp_path / "runs" / "t" / "fold1" / "best.pt", map_location="cpu", weights_only=True)
    assert "cls.w0" in ckpt["state_dict"] and ckpt["state_dict"]["cls.w0"].shape == (C, 8)
    m = build_model(ckpt["config"]["model"], 24, C, NORMAL, layout=[("videomae", 16), ("siglip", 8)])
    m.load_state_dict(ckpt["state_dict"])


def test_subsample_index_takes_nearest_segment_centres():
    from training.v3.head.train_head import subsample_index
    assert subsample_index(32, 32) == list(range(32))
    assert subsample_index(32, 16) == list(range(1, 32, 2))
    assert subsample_index(32, 8) == list(range(2, 32, 4))
    with pytest.raises(ValueError):
        subsample_index(32, 0)


def test_final_split_trains_on_everything_outside_anomaly_test(tmp_path):
    from training.v3.head import features as feats
    from training.v3.head.splits import make_split
    an = ucf_splits.load_anomaly_split()
    test_ids = sorted(v for v, s in an.items() if s == "test")[:30]
    extra = [v for v in sorted(ucf_splits.load_ar_folds()) if an.get(v) != "test"][:60]
    write_fake_features(tmp_path, test_ids + extra, with_xclip=False)
    bank = feats.load_feature_bank(tmp_path, ["siglip"], with_xclip=False, log=lambda *_: None)
    s = make_split(bank, "final", None, ensemble_k=1)
    assert set(s["test"]) == set(test_ids)
    assert not set(s["train"] + s["val"]) & set(an_t for an_t, sp in an.items() if sp == "test")
    assert len(s["train"]) + len(s["val"]) + sum(len(v) for v in s["purged"].values()) >= len(extra) - 1


def test_eval_segments_written(ar_feature_dir, tmp_path):
    from training.v3.head import train_head
    root, _ = ar_feature_dir
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("backbones: [siglip]\nmodel: {type: mil, hidden: 16}\ntrain: {eval_segments: [16, 8]}\n")
    summary = train_head.main(["--config", str(cfg_path), "--features-dir", str(root), "--runs-dir",
                               str(tmp_path / "runs"), "--exp-name", "seg", "--folds", "1", "--epochs", "3",
                               "--device", "cpu"])
    d = tmp_path / "runs" / "seg" / "fold1"
    assert (d / "predictions_16seg.csv").exists() and (d / "predictions_8seg.csv").exists()
    assert {"model@16seg", "model@8seg"} <= set(summary["test"])
    from training.v3.head import report
    text = report.main(["seg", "--runs-dir", str(tmp_path / "runs"), "--segments", "32,16,8"])
    assert "seg @8seg" in text


@pytest.fixture(scope="module")
def ar_feature_dir(tmp_path_factory):
    root = tmp_path_factory.mktemp("features4")
    ids = sorted(ucf_splits.load_ar_folds())
    write_fake_features(root, ids)
    return root, ids
