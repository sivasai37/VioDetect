"""
live_frames.py  (Phase 9.1)
===========================
Live Camera: a rolling window of browser-captured JPEG frames (8 fps, 320x240, each with its capture time)
-> the same 16 x 4 frames the fast model was trained on.

The window is treated as a virtual 30 fps video and the training layout is applied unchanged
(``training/v3/extract/clip_sampling.py``: 32 segments, each a 16-frame clip with stride 4, i.e. ~2 s,
4 frames used per clip). For every target frame the captured frame nearest in time is picked; at 8 fps
that is within 0.0625 s (within 0.125 s in the window's last frame period). Preprocessing is the training code (``frames_to_tensor`` + ``preprocess_siglip``).

Caveat (docs/v3_phase9_live_plan.md, C): a 16-s window is much shorter than the whole videos the threshold
was fitted on (clips overlap on a short window), so live results are less validated than upload results.
"""

from typing import Dict, List, Sequence

import cv2
import numpy as np
import torch

from inference import video_features as vf

cs, bb = vf.cs, vf.bb

VIRTUAL_FPS = 30.0
MAX_FRAMES = 160
MAX_FRAME_BYTES = 200_000
MAX_TOTAL_BYTES = 8_000_000
MIN_FRAMES = 16
MIN_WINDOW_S = 4.0


class LiveInputError(ValueError):
    """The request's frames can't be analysed (count, size, order, unreadable JPEG)."""


def check_blobs(blobs: Sequence[bytes], timestamps_ms: Sequence[float]) -> None:
    if len(blobs) != len(timestamps_ms):
        raise LiveInputError(f"{len(blobs)} frames but {len(timestamps_ms)} timestamps")
    if len(blobs) < MIN_FRAMES:
        raise LiveInputError(f"at least {MIN_FRAMES} frames are needed, got {len(blobs)}")
    if len(blobs) > MAX_FRAMES:
        raise LiveInputError(f"at most {MAX_FRAMES} frames per request, got {len(blobs)}")
    big = max(len(b) for b in blobs)
    if big > MAX_FRAME_BYTES:
        raise LiveInputError(f"a frame is {big} bytes; the limit is {MAX_FRAME_BYTES}")
    if sum(len(b) for b in blobs) > MAX_TOTAL_BYTES:
        raise LiveInputError(f"frames exceed {MAX_TOTAL_BYTES} bytes in total")
    t = np.asarray(timestamps_ms, dtype=np.float64)
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) < 0):
        raise LiveInputError("timestamps must be finite and in capture order")
    if (t[-1] - t[0]) / 1000.0 < MIN_WINDOW_S:
        raise LiveInputError(f"the window must span at least {MIN_WINDOW_S:g} s")


def decode_jpegs(blobs: Sequence[bytes]) -> np.ndarray:
    """JPEG bytes -> uint8 RGB [N, H, W, 3]. All frames must have the same size."""
    out: List[np.ndarray] = []
    for i, b in enumerate(blobs):
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise LiveInputError(f"frame {i} is not a readable JPEG")
        if out and img.shape != out[0].shape:
            raise LiveInputError(f"frame {i} is {img.shape[1]}x{img.shape[0]}, the first is "
                                 f"{out[0].shape[1]}x{out[0].shape[0]}")
        out.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    return np.stack(out)


def window_layout(timestamps_ms: Sequence[float], segment_index: Sequence[int]) -> Dict[str, object]:
    """Training layout on the window, and the captured frame picked for each of the k x 4 target frames.

    Returns pick [k, 4] (indices into the captured frames), num_frames / fps of the virtual video,
    segment_bounds [32, 2] (virtual frames; the head turns them into seconds from the window start),
    duration_s and max_gap_s (largest |captured time - target time|)."""
    t = np.asarray(timestamps_ms, dtype=np.float64)
    rel = (t - t[0]) / 1000.0
    step = float(np.median(np.diff(rel))) if len(rel) > 1 else 1.0 / VIRTUAL_FPS
    duration = float(rel[-1] + step)                                    # last frame covers one frame period
    n = max(1, int(round(duration * VIRTUAL_FPS)))
    s = cs.segment_clip_indices(n, VIRTUAL_FPS)
    sub = cs.sub_positions(cs.CLIP_LEN, cs.SIGLIP_FRAMES_PER_CLIP)
    target = s["clip_idx"][np.asarray(segment_index)][:, sub] / VIRTUAL_FPS      # seconds from window start
    j = np.clip(np.searchsorted(rel, target), 1, len(rel) - 1)
    pick = np.where(np.abs(rel[j - 1] - target) <= np.abs(rel[j] - target), j - 1, j)
    return {"pick": pick.astype(np.int64), "num_frames": n, "fps": VIRTUAL_FPS,
            "segment_bounds": s["segment_bounds"], "duration_s": round(duration, 3),
            "max_gap_s": round(float(np.max(np.abs(rel[pick] - target))), 4)}


@torch.no_grad()
def features_from_frames(frames: np.ndarray, encoder, pick: np.ndarray, chunk: int = 32) -> torch.Tensor:
    """Segment embeddings [k, D] from the picked frames, exactly as ``extract_segments`` does for a file."""
    dev = encoder.device
    rows = pick.reshape(-1)
    embs = []
    for b in range(0, len(rows), chunk):
        x01 = bb.frames_to_tensor(frames[rows[b:b + chunk]], dev)
        embs.append(encoder.encode(bb.preprocess_siglip(x01, encoder.image_size).to(encoder.dtype)))
        del x01
    emb = torch.cat(embs).view(pick.shape[0], cs.SIGLIP_FRAMES_PER_CLIP, -1).mean(1)
    return emb.half().float().cpu()
