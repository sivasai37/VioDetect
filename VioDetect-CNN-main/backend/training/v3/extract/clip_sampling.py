"""
clip_sampling.py
================
Single definition of how VioDetect v3 turns a video into T segment clips.
Used by feature extraction (Kaggle + local) and, later, by API inference, so
training and serving always see identically sampled clips.

* The video is split into ``num_segments`` (T=32) equal temporal segments.
* One clip of ``clip_len`` (16) frames is taken around each segment's centre.
* Frame stride is chosen from the FPS so a clip covers ~2 s
  (30 fps -> stride 4 -> 61 frames ~ 2.0 s), matching VideoMAE's Kinetics
  training (16 frames x sample-rate 4). Short videos give overlapping clips;
  indices are clamped to the video.

Self-contained (NumPy only) so it can run on Kaggle without the backend.
"""

from typing import Dict

import numpy as np

NUM_SEGMENTS = 32
CLIP_LEN = 16
CLIP_SECONDS = 2.0
SIGLIP_FRAMES_PER_CLIP = 4      # positions within the 16-frame clip
XCLIP_FRAMES_PER_CLIP = 8       # X-CLIP B/32 was trained on 8-frame clips


def clip_stride(fps: float, clip_len: int = CLIP_LEN, clip_seconds: float = CLIP_SECONDS) -> int:
    """Frame stride so that ``clip_len`` frames span about ``clip_seconds``."""
    if not fps or fps <= 0:
        fps = 30.0
    return max(1, int(round(clip_seconds * fps / clip_len)))


def segment_clip_indices(num_frames: int, fps: float, num_segments: int = NUM_SEGMENTS,
                         clip_len: int = CLIP_LEN) -> Dict[str, np.ndarray]:
    """
    Returns
    -------
    dict with
      ``clip_idx``     int64 [T, clip_len]  frame indices of each segment clip
      ``segment_bounds`` int64 [T, 2]       [start, end) frame range of each segment
      ``stride``       int                  frame stride used inside a clip
    """
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    stride = clip_stride(fps, clip_len)
    span = (clip_len - 1) * stride + 1
    bounds = np.linspace(0, num_frames, num_segments + 1)
    clip_idx = np.empty((num_segments, clip_len), dtype=np.int64)
    seg_bounds = np.empty((num_segments, 2), dtype=np.int64)
    for i in range(num_segments):
        lo, hi = bounds[i], bounds[i + 1]
        centre = (lo + hi) / 2.0
        start = int(round(centre - span / 2.0))
        clip_idx[i] = np.clip(start + np.arange(clip_len) * stride, 0, num_frames - 1)
        seg_bounds[i] = (int(np.floor(lo)), max(int(np.floor(lo)) + 1, int(np.ceil(hi))))
    return {"clip_idx": clip_idx, "segment_bounds": seg_bounds, "stride": stride}


def sub_positions(clip_len: int, k: int) -> np.ndarray:
    """``k`` evenly spread positions inside a clip (e.g. 4 of 16 -> [0, 5, 10, 15])."""
    return np.round(np.linspace(0, clip_len - 1, k)).astype(np.int64)


def video_level_indices(num_frames: int, k: int) -> np.ndarray:
    """``k`` frame indices spread uniformly over the whole video (segment centres)."""
    edges = np.linspace(0, num_frames, k + 1)
    return np.clip(((edges[:-1] + edges[1:]) / 2).astype(np.int64), 0, num_frames - 1)


def all_needed_indices(num_frames: int, fps: float, num_segments: int = NUM_SEGMENTS,
                       clip_len: int = CLIP_LEN, video_level_k: int = XCLIP_FRAMES_PER_CLIP) -> Dict[str, np.ndarray]:
    """Clip indices plus the sorted unique set of frames that must be decoded."""
    s = segment_clip_indices(num_frames, fps, num_segments, clip_len)
    s["video_idx"] = video_level_indices(num_frames, video_level_k)
    s["unique"] = np.unique(np.concatenate([s["clip_idx"].ravel(), s["video_idx"]]))
    return s
