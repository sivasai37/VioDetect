"""
video_io.py
===========
Video decoding and verified Hugging Face downloads for v3 feature extraction.

* ``open_video``  -> (num_frames, fps) using decord, falling back to OpenCV.
* ``read_frames`` -> uint8 RGB frames [N, H, W, 3] for sorted frame indices.
* ``download_hub_file`` -> resumable, SHA-256-verified download.

Self-contained (no backend imports) so it can run on Kaggle.
"""

import hashlib
import os
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

CHUNK = 8 * 1024 * 1024


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

def _decord():
    try:
        import decord
        decord.bridge.set_bridge("native")
        return decord
    except ImportError:
        return None


def open_video(path: Path) -> Tuple[int, float]:
    """Frame count and FPS of a video."""
    decord = _decord()
    if decord is not None:
        try:
            vr = decord.VideoReader(str(path), num_threads=1)
            return len(vr), float(vr.get_avg_fps())
        except Exception:
            pass
    import cv2
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise IOError(f"cannot open video: {path}")
        return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    finally:
        cap.release()


def read_frames(path: Path, indices: np.ndarray) -> Tuple[np.ndarray, str]:
    """
    Decode the given (sorted, unique) frame indices as uint8 RGB [N, H, W, 3].
    Returns (frames, backend_used). Frames that cannot be decoded are filled
    with the nearest previously decoded frame (backend string notes it).
    """
    decord = _decord()
    if decord is not None:
        try:
            vr = decord.VideoReader(str(path), num_threads=1)
            idx = np.clip(indices, 0, len(vr) - 1)
            return vr.get_batch(idx.tolist()).asnumpy(), "decord"
        except Exception:
            pass
    return _read_frames_cv2(path, indices)


def _read_frames_cv2(path: Path, indices: np.ndarray) -> Tuple[np.ndarray, str]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video: {path}")
    frames, last, pos, failed = [], None, 0, 0
    try:
        for target in indices.tolist():
            if target - pos > 64 or target < pos:
                cap.set(cv2.CAP_PROP_POS_FRAMES, target)
                pos = target
            while pos < target:
                cap.grab()
                pos += 1
            ok, frame = cap.read()
            pos += 1
            if ok:
                last = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            else:
                failed += 1
            if last is None:
                continue
            frames.append(last)
    finally:
        cap.release()
    if not frames:
        raise IOError(f"no decodable frames: {path}")
    while len(frames) < len(indices):      # leading failures: pad with first good frame
        frames.insert(0, frames[0])
    return np.stack(frames), f"cv2(failed={failed})" if failed else "cv2"


# ---------------------------------------------------------------------------
# Hugging Face download
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def download_hub_file(repo: str, revision: str, hub_path: str, dest: Path,
                      size: Optional[int] = None, sha256: Optional[str] = None,
                      token: Optional[str] = None, retries: int = 5) -> Path:
    """Resumable download of one file from a HF *dataset* repo, verified by size + SHA-256."""
    import requests

    url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{hub_path}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    last_err: Optional[Exception] = None
    for attempt in range(1, retries + 1):
        try:
            have = part.stat().st_size if part.exists() else 0
            headers = {"Authorization": f"Bearer {token}"} if token else {}
            if have:
                headers["Range"] = f"bytes={have}-"
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code != 416:
                    r.raise_for_status()
                    mode = "ab" if (have and r.status_code == 206) else "wb"
                    with open(part, mode) as fh:
                        for block in r.iter_content(CHUNK):
                            fh.write(block)
            if size is not None and part.stat().st_size != size:
                raise IOError(f"size {part.stat().st_size} != expected {size}")
            if sha256 is not None and sha256_file(part) != sha256:
                part.unlink()
                raise IOError("SHA-256 mismatch")
            os.replace(part, dest)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(min(60, 5 * attempt))
    raise IOError(f"download failed for {hub_path}: {last_err}")
