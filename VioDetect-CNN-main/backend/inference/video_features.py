"""
video_features.py
=================
Uploaded video -> segment features, identical to the training features (Phase 2 extractor), for the
segments a bundle uses.

* Sampling, decoding and preprocessing are the training code itself (``training/v3/extract``:
  ``clip_sampling.segment_clip_indices`` on the full 32-segment layout, ``sub_positions`` -> 4 frames per
  segment, ``video_io.read_frames`` (decord), ``backbones.preprocess_siglip``). Only the bundle's segment
  positions are decoded and encoded, so 8 segments cost 8/32 of a full extraction.
* Only the **vision tower** is loaded (``SiglipVisionModel``), in fp16 on CUDA, at the pinned revision of the
  bundle's feature contract. Its ``pooler_output`` is what ``SiglipModel.get_image_features`` returns.
* Like the cached features, the segment embedding is the mean of its 4 frame embeddings, stored as fp16
  (then used as float32), so the heads see the same rounding as in training.
"""

import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

BACKEND = Path(__file__).resolve().parents[1]
EXTRACT = BACKEND / "training" / "v3" / "extract"
sys.path.insert(0, str(BACKEND))
sys.path.insert(0, str(EXTRACT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import backbones as bb  # noqa: E402  (training/v3/extract)
import clip_sampling as cs  # noqa: E402
from video_io import open_video, read_frames  # noqa: E402


def backbone_key(model_id: str) -> str:
    """Feature-contract model id -> key in training/v3/extract/backbones.MODELS (kind 'siglip')."""
    keys = [k for k, v in bb.MODELS.items() if v["id"] == model_id and v["kind"] == "siglip"]
    if len(keys) != 1:
        raise ValueError(f"no unique SigLIP backbone for {model_id}: {keys}")
    return keys[0]


class SiglipVisionEncoder:
    """Vision tower only, at the pinned revision; fp16 on CUDA, fp32 on CPU."""

    def __init__(self, model_id: str, revision: str, device: str = "cuda", batch_images: Optional[int] = None) -> None:
        from transformers import SiglipVisionModel
        self.key = backbone_key(model_id)
        cfg = bb.MODELS[self.key]
        if cfg["revision"] != revision:
            raise ValueError(f"{model_id}: bundle wants revision {revision}, extractor pins {cfg['revision']}")
        self.model_id, self.revision = model_id, revision
        self.image_size = cfg["image_size"]
        self.device = torch.device(device)
        self.dtype = torch.float16 if self.device.type == "cuda" else torch.float32
        # 384 px (so400m): 8 images per GPU batch keeps the MX450 (2 GB) below ~1.9 GB in use (Phase 7.5)
        self.batch_images = batch_images or (16 if self.image_size <= 224 else 8)
        t = time.time()
        if self.dtype == torch.float16:
            # vision-only fp16 copy of the pinned checkpoint (inference/vision_weights.py): same weights,
            # ~1 GB instead of ~9.7 GB of commit memory while loading so400m
            from inference.vision_weights import vision_fp16_dir
            self.weights_dir = vision_fp16_dir(model_id, revision)
            self.model = SiglipVisionModel.from_pretrained(str(self.weights_dir), torch_dtype=self.dtype,
                                                           low_cpu_mem_usage=True).to(self.device).eval()
        else:
            self.weights_dir = None
            self.model = SiglipVisionModel.from_pretrained(model_id, revision=revision, torch_dtype=self.dtype,
                                                           low_cpu_mem_usage=True).to(self.device).eval()
        self.load_seconds = time.time() - t

    @torch.no_grad()
    def encode(self, images: torch.Tensor) -> torch.Tensor:
        """images [N, 3, S, S] normalised (self.dtype, on device) -> [N, D] float32."""
        out = [self.model(pixel_values=images[b:b + self.batch_images]).pooler_output.float()
               for b in range(0, images.shape[0], self.batch_images)]
        return torch.cat(out)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def extract_segments(path: Path, encoder: SiglipVisionEncoder, segment_index: Sequence[int],
                     chunk: int = 32, on_stage=None) -> Dict[str, object]:
    """Features of the given segment positions (of the 32-segment training layout) of one video.

    Returns emb [k, D] float32 (fp16-rounded), plus num_frames, fps, segment_bounds [32, 2] and timings.
    ``on_stage(stage, fraction)``: optional progress callback ("features" once decoding is done)."""
    t0 = time.time()
    n, fps = open_video(Path(path))
    s = cs.segment_clip_indices(n, fps)                                   # full layout, as in training
    sub = cs.sub_positions(cs.CLIP_LEN, cs.SIGLIP_FRAMES_PER_CLIP)
    idx = s["clip_idx"][np.asarray(segment_index)][:, sub]                # [k, 4] frame numbers
    unique = np.unique(idx)
    frames, backend = read_frames(Path(path), unique)                     # uint8 [U, H, W, 3]
    rows = np.searchsorted(unique, idx.reshape(-1))
    t_decode = time.time() - t0
    if on_stage is not None:
        on_stage("features", 0.1)

    dev = encoder.device
    _sync(dev)
    t1 = time.time()
    embs = []
    for b in range(0, len(rows), chunk):
        x01 = bb.frames_to_tensor(frames[rows[b:b + chunk]], dev)
        embs.append(encoder.encode(bb.preprocess_siglip(x01, encoder.image_size).to(encoder.dtype)))
        del x01
    emb = torch.cat(embs).view(len(segment_index), cs.SIGLIP_FRAMES_PER_CLIP, -1).mean(1)
    _sync(dev)
    t_encode = time.time() - t1
    return {"emb": emb.half().float().cpu(), "num_frames": int(n), "fps": float(fps),
            "segment_bounds": s["segment_bounds"], "decode_backend": backend,
            "timing_s": {"decode": t_decode, "encode": t_encode}}


def snapshot_jpeg(path: Path, segment: int, quality: int = 85) -> Dict[str, object]:
    """JPEG of the middle frame of one segment (of the 32-segment training layout), e.g. the timeline peak.
    Returns {"jpeg": bytes, "frame": int, "t": seconds}."""
    import cv2
    n, fps = open_video(Path(path))
    s = cs.segment_clip_indices(n, fps)
    frame = int(s["clip_idx"][int(segment)][cs.CLIP_LEN // 2])
    img, _ = read_frames(Path(path), np.array([frame]))
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img[0], cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return {"jpeg": buf.tobytes(), "frame": frame, "t": round(frame / fps, 2) if fps else None}
