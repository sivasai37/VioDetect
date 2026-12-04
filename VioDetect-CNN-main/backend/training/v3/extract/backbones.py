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


_KIND_TO_ENCODER = {"videomae": VideoMAEEncoder, "siglip": SiglipEncoder, "xclip": XClipZeroShot}


def build_encoder(key: str, device: torch.device, dtype: torch.dtype):
    return _KIND_TO_ENCODER[MODELS[key]["kind"]](device, dtype, key=key)
