"""
backbones.py
============
Frozen backbones for VioDetect v3 feature extraction, with GPU preprocessing
that reproduces each model's pinned Hugging Face preprocessor config:

=============  =========================================  ===============================
key            model (pinned revision)                    preprocessing
=============  =========================================  ===============================
videomae       MCG-NJU/videomae-base-finetuned-kinetics   short side 224, centre crop 224,
                                                          ImageNet mean/std, 16-frame clips
siglip         google/siglip2-base-patch16-224            resize 224x224, mean/std 0.5
xclip          microsoft/xclip-base-patch32 (zero-shot)   same as videomae, 8-frame clips
=============  =========================================  ===============================

All resizes are bilinear (``resample: 2`` in every config) with antialiasing.
Self-contained (torch + transformers only) so it runs on Kaggle.
"""

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

# Must match backend/utils/constants.py (checked by tests).
CLASS_NAMES = [
    "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion",
    "Fighting", "NormalVideos", "RoadAccidents", "Robbery", "Shooting",
    "Shoplifting", "Stealing", "Vandalism",
]

# kind: which preprocessing + encoder class; image_size: SigLIP input resolution.
MODELS = {
    "videomae": {"id": "MCG-NJU/videomae-base-finetuned-kinetics",
                 "revision": "488eb9a0565f257b32866000305c8178965eb9f6",
                 "dir": "videomae_base_k400", "kind": "videomae"},
    "siglip": {"id": "google/siglip2-base-patch16-224",
               "revision": "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2",
               "dir": "siglip2_base_224", "kind": "siglip", "image_size": 224},
    "xclip": {"id": "microsoft/xclip-base-patch32",
              "revision": "a2e27a78a2b5d802e894b8a1ef14f3a8ce490963",
              "dir": "xclip_b32_zeroshot", "kind": "xclip"},
    # Stronger, heavier backbones (Kaggle only; too slow for the 2 GB MX450 at inference time).
    "videomae_large": {"id": "MCG-NJU/videomae-large-finetuned-kinetics",
                       "revision": "0f6adcd5f6902900aa0281f9daacfe52bb3c4ad4",
                       "dir": "videomae_large_k400", "kind": "videomae"},
    "siglip_so400m": {"id": "google/siglip2-so400m-patch14-384",
                      "revision": "e8e487298228002f3d8a82e0cd5c8ea9c567f57f",
                      "dir": "siglip2_so400m_384", "kind": "siglip", "image_size": 384},
}

# Phase 5 (b): person-centric crops. RT-DETR R50 (COCO+Objects365), Apache-2.0, via transformers.
# Its preprocessor: resize to 640x640 (bilinear), rescale 1/255, no mean/std normalisation; label 0 = person.
DETECTOR = {"id": "PekingU/rtdetr_r50vd_coco_o365", "revision": "457857cec8ac28ddede40ecee9eed2beca321af8",
            "image_size": 640, "person_label": 0, "licence": "apache-2.0"}
MODELS["siglip_person"] = {**MODELS["siglip"], "dir": "siglip2_base_224_person", "kind": "siglip_person",
                           "detector": DETECTOR, "person_threshold": 0.5, "margin": 0.15, "min_side": 0.25}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
SIGLIP_MEAN = (0.5, 0.5, 0.5)
SIGLIP_STD = (0.5, 0.5, 0.5)

# Zero-shot prompts for X-CLIP, fixed before any evaluation (one per class, CLASS_NAMES order).
CLASS_PROMPTS = {
    "Abuse": "a CCTV video of a person abusing a child, an elderly person or an animal",
    "Arrest": "a CCTV video of police officers arresting a person",
    "Arson": "a CCTV video of a person setting fire to a building or a car",
    "Assault": "a CCTV video of a person attacking and beating another person",
    "Burglary": "a CCTV video of a burglar breaking into a house or a shop",
    "Explosion": "a CCTV video of an explosion",
    "Fighting": "a CCTV video of people fighting each other",
    "NormalVideos": "a CCTV video of people doing normal everyday activities",
    "RoadAccidents": "a CCTV video of a car crash on the road",
    "Robbery": "a CCTV video of an armed robbery of a store or a person",
    "Shooting": "a CCTV video of a person shooting a gun",
    "Shoplifting": "a CCTV video of a person shoplifting items in a store",
    "Stealing": "a CCTV video of a person stealing a car or someone's belongings",
    "Vandalism": "a CCTV video of a person vandalizing property",
}


# ---------------------------------------------------------------------------
# GPU preprocessing
# ---------------------------------------------------------------------------

def frames_to_tensor(frames: np.ndarray, device: torch.device) -> torch.Tensor:
    """uint8 [N, H, W, 3] -> float32 [N, 3, H, W] in [0, 1] on ``device``."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).to(device, non_blocking=True)
    return x.permute(0, 3, 1, 2).float().div_(255.0)


def resize_short_center_crop(x: torch.Tensor, short: int = 224, crop: int = 224) -> torch.Tensor:
    h, w = x.shape[-2:]
    scale = short / min(h, w)
    nh, nw = max(short, int(round(h * scale))), max(short, int(round(w * scale)))
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    top, left = (nh - crop) // 2, (nw - crop) // 2
    return x[..., top:top + crop, left:left + crop]


def resize_square(x: torch.Tensor, size: int = 224) -> torch.Tensor:
    return F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False, antialias=True)


def normalize(x: torch.Tensor, mean, std) -> torch.Tensor:
    m = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    s = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - m) / s


def preprocess_videomae(x01: torch.Tensor) -> torch.Tensor:
    """Shared by VideoMAE and X-CLIP (identical configs)."""
    return normalize(resize_short_center_crop(x01, 224, 224), IMAGENET_MEAN, IMAGENET_STD)


def preprocess_siglip(x01: torch.Tensor, size: int = 224) -> torch.Tensor:
    return normalize(resize_square(x01, size), SIGLIP_MEAN, SIGLIP_STD)


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------

class VideoMAEEncoder:
    def __init__(self, device: torch.device, dtype: torch.dtype, key: str = "videomae") -> None:
        from transformers import VideoMAEForVideoClassification
        self.key = key
        cfg = MODELS[key]
        self.model = VideoMAEForVideoClassification.from_pretrained(
            cfg["id"], revision=cfg["revision"], torch_dtype=dtype).to(device).eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def __call__(self, clips: torch.Tensor) -> Dict[str, torch.Tensor]:
        """clips [B, 16, 3, 224, 224] normalised -> emb [B, 768 | 1024], k400_logits [B, 400]."""
        m = self.model
        seq = m.videomae(pixel_values=clips)[0]
        pooled = m.fc_norm(seq.mean(1)) if m.fc_norm is not None else seq[:, 0]
        return {"emb": pooled, "k400_logits": m.classifier(pooled)}


class SiglipEncoder:
    def __init__(self, device: torch.device, dtype: torch.dtype, key: str = "siglip") -> None:
        from transformers import AutoModel
        self.key = key
        cfg = MODELS[key]
        self.image_size = cfg["image_size"]
        self.model = AutoModel.from_pretrained(cfg["id"], revision=cfg["revision"],
                                               torch_dtype=dtype).to(device).eval()

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        """images [N, 3, S, S] normalised -> [N, 768 | 1152] pooled image embeddings."""
        return self.model.get_image_features(pixel_values=images)


class XClipZeroShot:
    def __init__(self, device: torch.device, dtype: torch.dtype, key: str = "xclip") -> None:
        from transformers import AutoTokenizer, XCLIPModel
        self.key = key
        cfg = MODELS[key]
        self.model = XCLIPModel.from_pretrained(cfg["id"], revision=cfg["revision"],
                                                torch_dtype=dtype).to(device).eval()
        tok = AutoTokenizer.from_pretrained(cfg["id"], revision=cfg["revision"])
        prompts: List[str] = [CLASS_PROMPTS[c] for c in CLASS_NAMES]
        enc = tok(prompts, padding=True, return_tensors="pt")
        self.input_ids = enc["input_ids"].to(device)
        self.attention_mask = enc["attention_mask"].to(device)
        self.prompts = prompts

    @torch.no_grad()
    def __call__(self, clips: torch.Tensor) -> torch.Tensor:
        """clips [B, 8, 3, 224, 224] normalised -> zero-shot logits [B, 14]."""
        out = self.model(input_ids=self.input_ids, attention_mask=self.attention_mask, pixel_values=clips)
        return out.logits_per_video


def person_union_boxes(scores: torch.Tensor, boxes_cxcywh: torch.Tensor, threshold: float):
    """Union box of all detections whose person score >= threshold, per frame.

    scores [N, Q] (sigmoid person scores), boxes_cxcywh [N, Q, 4] normalised to [0, 1].
    Returns (xyxy [N, 4] normalised; full frame where no person), n_persons [N] (int).
    """
    cx, cy, w, h = boxes_cxcywh.unbind(-1)
    xyxy = torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1).clamp(0, 1)
    keep = scores >= threshold
    big, small = torch.tensor(2.0, device=xyxy.device), torch.tensor(-1.0, device=xyxy.device)
    x0 = torch.where(keep, xyxy[..., 0], big).min(1).values
    y0 = torch.where(keep, xyxy[..., 1], big).min(1).values
    x1 = torch.where(keep, xyxy[..., 2], small).max(1).values
    y1 = torch.where(keep, xyxy[..., 3], small).max(1).values
    n = keep.sum(1)
    out = torch.stack([x0, y0, x1, y1], -1)
    full = torch.tensor([0.0, 0.0, 1.0, 1.0], device=out.device)
    return torch.where((n > 0)[:, None], out, full), n


def square_crop_boxes(xyxy: torch.Tensor, height: int, width: int, margin: float, min_side: float) -> torch.Tensor:
    """Normalised union boxes -> pixel crop boxes: grow by ``margin`` per side, make square (longer side,
    at least ``min_side`` x the shorter frame side), shift inside the frame; capped at the frame size."""
    x0, y0, x1, y1 = (xyxy * torch.tensor([width, height, width, height], device=xyxy.device)).unbind(-1)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = torch.maximum(x1 - x0, y1 - y0) * (1 + 2 * margin)
    side = side.clamp(min=min_side * min(height, width))
    sw, sh = side.clamp(max=width), side.clamp(max=height)
    nx0 = (cx - sw / 2).clamp(min=0)
    nx0 = torch.minimum(nx0, width - sw)
    ny0 = (cy - sh / 2).clamp(min=0)
    ny0 = torch.minimum(ny0, height - sh)
    return torch.stack([nx0, ny0, nx0 + sw, ny0 + sh], -1)


class PersonCropSiglip:
    """RT-DETR person detection -> one square crop around all people per frame -> SigLIP2-B embedding.

    Frames without a person (score < threshold) are encoded whole, so the output always has one
    embedding per frame; ``n_persons`` says which frames had people."""

    def __init__(self, device: torch.device, dtype: torch.dtype, key: str = "siglip_person") -> None:
        from transformers import AutoModel, RTDetrForObjectDetection
        self.key = key
        cfg = MODELS[key]
        self.cfg = cfg
        self.image_size = cfg["image_size"]
        self.siglip = AutoModel.from_pretrained(cfg["id"], revision=cfg["revision"],
                                                torch_dtype=dtype).to(device).eval()
        d = cfg["detector"]
        self.detector = RTDetrForObjectDetection.from_pretrained(d["id"], revision=d["revision"],
                                                                 torch_dtype=dtype).to(device).eval()
        if self.detector.config.id2label[d["person_label"]] != "person":
            raise ValueError("detector label map changed: expected 'person' at index 0")
        self.dtype = dtype

    @torch.no_grad()
    def __call__(self, x01: torch.Tensor) -> Dict[str, torch.Tensor]:
        """x01 [N, 3, H, W] in [0, 1] (raw frames) -> emb [N, D], boxes [N, 4] (normalised xyxy crop),
        n_persons [N]."""
        from torchvision.ops import roi_align
        d = self.cfg["detector"]
        N, _, H, W = x01.shape
        det_in = F.interpolate(x01, size=(d["image_size"], d["image_size"]), mode="bilinear",
                               align_corners=False).to(self.dtype)
        out = self.detector(pixel_values=det_in)
        scores = torch.sigmoid(out.logits[..., d["person_label"]].float())
        union, n = person_union_boxes(scores, out.pred_boxes.float(), self.cfg["person_threshold"])
        crop = square_crop_boxes(union, H, W, self.cfg["margin"], self.cfg["min_side"])
        rois = torch.cat([torch.arange(N, device=x01.device, dtype=torch.float32)[:, None], crop], 1)
        crops = roi_align(x01.float(), rois, output_size=(self.image_size, self.image_size),
                          spatial_scale=1.0, sampling_ratio=2, aligned=True)
        imgs = normalize(crops, SIGLIP_MEAN, SIGLIP_STD).to(self.dtype)
        emb = self.siglip.get_image_features(pixel_values=imgs)
        box_norm = crop / torch.tensor([W, H, W, H], device=crop.device, dtype=crop.dtype)
        return {"emb": emb, "boxes": box_norm, "n_persons": n}


_KIND_TO_ENCODER = {"videomae": VideoMAEEncoder, "siglip": SiglipEncoder, "xclip": XClipZeroShot,
                    "siglip_person": PersonCropSiglip}


def build_encoder(key: str, device: torch.device, dtype: torch.dtype):
    return _KIND_TO_ENCODER[MODELS[key]["kind"]](device, dtype, key=key)
