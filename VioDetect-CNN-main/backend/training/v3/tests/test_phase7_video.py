"""Phase 7.2: uploaded video -> features uses the training sampling and matches the Kaggle features.

CPU only and small (2 segments of one local UCF video), so it can run next to nothing else heavy.
Skipped when the raw video, the cached features or the SigLIP2-B weights are absent.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from inference.video_features import SiglipVisionEncoder, backbone_key, extract_segments  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402

sys.path.insert(0, str(V3_DIR / "extract"))
import backbones as bb  # noqa: E402

VID = "Abuse030_x264"


def test_backbone_key_and_pinned_revision():
    assert backbone_key("google/siglip2-base-patch16-224") == "siglip"
    assert backbone_key("google/siglip2-so400m-patch14-384") == "siglip_so400m"
    with pytest.raises(ValueError, match="revision"):
        SiglipVisionEncoder("google/siglip2-base-patch16-224", "0" * 40, device="cpu")


def test_local_features_match_kaggle_features():
    man = {v["video_id"]: v for v in json.loads((V3_DIR / "data" / "manifest.json").read_text(encoding="utf-8"))["videos"]}
    raw = V3_DIR / "data" / man[VID]["rel_path"]
    cached_p = V3_DIR / "features" / bb.MODELS["siglip"]["dir"] / f"{VID}.pt"
    if not raw.exists() or not cached_p.exists():
        pytest.skip("raw video or cached features not present")
    cfg = bb.MODELS["siglip"]
    try:
        enc = SiglipVisionEncoder(cfg["id"], cfg["revision"], device="cpu")
    except OSError:
        pytest.skip("SigLIP2-B weights not in the local cache")
    seg = [3, 20]
    f = extract_segments(raw, enc, seg)
    cached = torch.load(cached_p, map_location="cpu", weights_only=True)
    assert f["num_frames"] == cached["num_frames"] and f["fps"] == pytest.approx(float(cached["fps"]))
    assert np.array_equal(f["segment_bounds"], cached["segment_bounds"].numpy())
    assert f["emb"].shape == (2, 768) and f["emb"].dtype == torch.float32
    cos = F.cosine_similarity(f["emb"], cached["emb"].float()[seg], dim=1)
    assert (cos > 0.999).all(), cos


def test_vision_fp16_copy_is_bit_identical():
    """inference/vision_weights.py: the low-memory vision-only fp16 copy equals from_pretrained(torch_dtype=fp16)."""
    from transformers import SiglipVisionModel
    from inference.vision_weights import vision_fp16_dir
    cfg = bb.MODELS["siglip"]
    try:
        d = vision_fp16_dir(cfg["id"], cfg["revision"])
        ref = SiglipVisionModel.from_pretrained(cfg["id"], revision=cfg["revision"], torch_dtype=torch.float16,
                                                local_files_only=True).state_dict()
    except OSError:
        pytest.skip("SigLIP2-B weights not in the local cache")
    new = SiglipVisionModel.from_pretrained(str(d), torch_dtype=torch.float16).state_dict()
    assert set(new) == set(ref) and all(torch.equal(new[k], ref[k]) for k in ref)
    meta = json.loads((d / "source.json").read_text(encoding="utf-8"))
    assert meta["revision"] == cfg["revision"] and meta["tensors"] == len(ref)
