"""Phase 5 (b) tests: person-centric crop geometry and the crop encoder (with a fake detector)."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "extract"))
import backbones as bb  # noqa: E402


# ---------------------------------------------------------------------------
# (b) person-centric crops
# ---------------------------------------------------------------------------

def test_person_union_box_and_fallback():
    scores = torch.tensor([[0.9, 0.8, 0.1], [0.2, 0.3, 0.1]])
    boxes = torch.tensor([[[0.2, 0.5, 0.2, 0.4], [0.6, 0.5, 0.2, 0.2], [0.9, 0.9, 0.1, 0.1]],
                          [[0.5, 0.5, 0.2, 0.2]] * 3])
    xyxy, n = bb.person_union_boxes(scores, boxes, 0.5)
    assert n.tolist() == [2, 0]
    assert torch.allclose(xyxy[0], torch.tensor([0.1, 0.3, 0.7, 0.7]))
    assert torch.allclose(xyxy[1], torch.tensor([0.0, 0.0, 1.0, 1.0]))        # no person -> full frame


def test_square_crop_boxes_square_inside_frame_with_min_side():
    H, W = 240, 320
    xyxy = torch.tensor([[0.1, 0.3, 0.7, 0.7],         # wide union
                         [0.95, 0.95, 1.0, 1.0],       # tiny box in the corner
                         [0.0, 0.0, 1.0, 1.0]])        # full frame
    b = bb.square_crop_boxes(xyxy, H, W, margin=0.15, min_side=0.25)
    w, h = b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]
    assert (b[:, 0] >= 0).all() and (b[:, 1] >= 0).all() and (b[:, 2] <= W + 1e-4).all() and (b[:, 3] <= H + 1e-4).all()
    # square of side 0.6*W*1.3 = 249.6 px; taller than the frame, so its height is capped at H (mild distortion)
    assert float(w[0]) == pytest.approx(0.6 * W * 1.3) and float(h[0]) == pytest.approx(H)
    assert float(w[1]) == pytest.approx(0.25 * H) and float(h[1]) == pytest.approx(0.25 * H)  # min side, shifted in
    assert float(w[2]) == W and float(h[2]) == H


def test_person_crop_encoder_crops_the_people_region():
    """Fake detector finds a 'person' in a red square; fake SigLIP returns mean RGB -> crop must be mostly red."""
    enc = object.__new__(bb.PersonCropSiglip)
    enc.cfg = {**bb.MODELS["siglip_person"], "margin": 0.0, "min_side": 0.1}
    enc.image_size, enc.dtype = 32, torch.float32
    Q = 5

    def detector(pixel_values):
        N = pixel_values.shape[0]
        logits = torch.full((N, Q, 80), -10.0)
        logits[:, 0, 0] = 10.0                                   # one confident person
        boxes = torch.tensor([0.25, 0.5, 0.2, 0.4]).repeat(N, Q, 1)   # cx, cy, w, h (normalised)
        return SimpleNamespace(logits=logits, pred_boxes=boxes)
    enc.detector = detector
    enc.siglip = SimpleNamespace(get_image_features=lambda pixel_values: pixel_values.mean((2, 3)))

    x = torch.zeros(2, 3, 100, 200)
    x[:, 0, 30:70, 30:70] = 1.0                                   # red block around (x 0.15-0.35, y 0.3-0.7)
    o = enc(x)
    red = (o["emb"][:, 0] * 0.5 + 0.5)                            # undo SigLIP normalisation of the mean
    assert o["n_persons"].tolist() == [1, 1]
    assert (red > 0.9).all()
    assert torch.allclose(o["boxes"][0], torch.tensor([0.15, 0.3, 0.35, 0.7]), atol=0.02)


def test_text_head_on_person_crops_uses_siglip_text_embeddings():
    """text_backbone: siglip_person shares the SigLIP2-B text embeddings (same model encoded the crops)."""
    from training.v3.head.model import build_model
    from training.v3.head.text_prompts import text_path
    if not text_path("siglip2_base_224").exists():
        pytest.skip("SigLIP2-B text embeddings not encoded")
    for layout, tb in ([[("siglip_person", 768)], "siglip_person"],
                       [[("siglip", 768), ("siglip_person", 768)], "siglip"]):
        in_dim = sum(d for _, d in layout)
        m = build_model({"type": "text_mil", "text_backbone": tb, "hidden": 16}, in_dim, 14, 7, layout=layout)
        out = m.eval()(torch.randn(2, 8, in_dim))
        assert out["video_logits"].shape == (2, 14) and out["seg_anomaly"].shape == (2, 8)
