r"""
live_windows.py  (Phase 9.4b)
=============================
16-s live windows cut from a stored video the way the browser captures them, and their features through the live
path itself. One copy of this code serves the Kaggle notebook (validation windows for the live threshold), the local
parity check (``inference/fit_live.py parity``) and ``inference/live_timing.py``.

* **Capture** (as in 9.1 ``live_timing``): 8 fps; at capture time t the frame shown is frame ``round(t * fps)``;
  resized to 320x240 (``cv2.INTER_AREA``, only if the size differs); JPEG quality 85; capture times in ms.
* **Analysis**: ``check_blobs`` -> ``decode_jpegs`` -> ``window_layout`` -> ``features_from_frames``
  (``inference/live_frames.py``), the same calls in the same order as ``V3Engine.analyze_live``, with the same
  encoder class (``inference/video_features.SiglipVisionEncoder``, vision tower, fp16, pinned revision).
* **Windows per video** (decision 2026-12-08, step 9.4b): 16-s windows, evenly spaced and at most 15 s apart (the
  default tick interval), the first at 0 s and the last ending at the video's end. A video of 16 s or less is one
  window over the whole video.

Extraction (Kaggle notebook ``training/v3/kaggle/viodetect_v3_live_windows.ipynb``; resumable, sharded)::

    python inference/live_windows.py --window-list live_window_list.json --out-dir /tmp/lw/s0 \
        --tmp-dir /tmp/lw/tmp0 --shard 0/2 --resume-from /kaggle/input --tar /kaggle/working/x.tar

writes one file per video, ``<out-dir>/live_windows/<video_id>.pt``:
``emb`` [W, k, D] fp16 (k = the fast bundle's segments), ``starts`` [W] (s), ``frames`` [W], ``window_s`` [W],
``max_gap_s`` [W], ``jpeg_bytes`` [W], plus the video's frame count / fps, the model id + revision, the segment
positions and the capture settings.
"""

import math
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from inference import live_frames as lf  # noqa: E402

LIVE_WINDOWS_VERSION = "9.4b-1"
FPS, WINDOW_S, INTERVAL_S, QUALITY = 8.0, 16.0, 15.0, 85
FRAME_W, FRAME_H = 320, 240
STAMP0_MS = 1_700_000_000_000.0
CAPTURE = {"fps": FPS, "window_s": WINDOW_S, "interval_s": INTERVAL_S, "jpeg_quality": QUALITY,
           "frame_size": [FRAME_W, FRAME_H], "resize": "cv2.INTER_AREA", "frame_at_t": "round(t * fps)"}


def window_starts(duration_s: float, window_s: float = WINDOW_S, interval_s: float = INTERVAL_S) -> List[float]:
    """Evenly spaced window starts covering the video, at most ``interval_s`` apart."""
    if duration_s <= window_s:
        return [0.0]
    n = int(math.ceil((duration_s - window_s) / interval_s - 1e-9)) + 1
    return [round(float(x), 3) for x in np.linspace(0.0, duration_s - window_s, n)]


def capture_times(start_s: float, duration_s: float) -> np.ndarray:
    """Capture times (s) of one window: 8 fps from ``start_s`` for 16 s, or to the video's end if shorter."""
    span = min(WINDOW_S, max(0.0, duration_s - start_s))
    return start_s + np.arange(int(math.floor(span * FPS + 1e-6))) / FPS


def encode_jpeg(rgb: np.ndarray) -> bytes:
    f = cv2.resize(rgb, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA) if rgb.shape[:2] != (FRAME_H, FRAME_W) else rgb
    ok, b = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
    if not ok:
        raise ValueError("JPEG encoding failed")
    return b.tobytes()


def window_jpegs(vr, times: Sequence[float]) -> Tuple[List[bytes], List[float]]:
    """decord ``VideoReader`` + capture times -> (JPEG blobs, capture times in ms), as the browser sends them."""
    fps = vr.get_avg_fps() or 30.0
    t = np.asarray(times, dtype=np.float64)
    idx = np.clip(np.round(t * fps).astype(int), 0, len(vr) - 1)
    frames = vr.get_batch(idx.tolist()).asnumpy()
    return [encode_jpeg(f) for f in frames], (STAMP0_MS + t * 1000).tolist()


def window_features(blobs: Sequence[bytes], stamps: Sequence[float], encoder, segment_index: Sequence[int]):
    """The live path of ``V3Engine.analyze_live`` up to the head: -> (emb [k, D] float32, layout dict)."""
    lf.check_blobs(blobs, stamps)
    frames = lf.decode_jpegs(blobs)
    lay = lf.window_layout(stamps, segment_index)
    emb = lf.features_from_frames(frames, encoder, lay["pick"])
    return emb, lay


def video_windows(vr, starts: Sequence[float], duration_s: float, encoder, segment_index: Sequence[int]) -> Dict:
    """All windows of one video -> the per-video record (see the module docstring); failed windows in ``skipped``."""
    import torch
    embs, keep, skipped = [], {k: [] for k in ("starts", "frames", "window_s", "max_gap_s", "jpeg_bytes")}, []
    for s in starts:
        try:
            blobs, stamps = window_jpegs(vr, capture_times(float(s), duration_s))
            emb, lay = window_features(blobs, stamps, encoder, segment_index)
        except lf.LiveInputError as exc:
            skipped.append({"start": float(s), "error": str(exc)})
            continue
        embs.append(emb.half())
        keep["starts"].append(float(s))
        keep["frames"].append(len(blobs))
        keep["window_s"].append(lay["duration_s"])
        keep["max_gap_s"].append(lay["max_gap_s"])
        keep["jpeg_bytes"].append(sum(map(len, blobs)))
    D = encoder.model.config.hidden_size
    out = {"emb": torch.stack(embs) if embs else torch.zeros(0, len(segment_index), D, dtype=torch.float16),
           "starts": torch.tensor(keep["starts"], dtype=torch.float64),
           "frames": torch.tensor(keep["frames"], dtype=torch.int32),
           "window_s": torch.tensor(keep["window_s"], dtype=torch.float32),
           "max_gap_s": torch.tensor(keep["max_gap_s"], dtype=torch.float32),
           "jpeg_bytes": torch.tensor(keep["jpeg_bytes"], dtype=torch.int64),
           "skipped": skipped}
    return out


# ---------------------------------------------------------------------------------------------------- extraction
def _log_to(path: Path):
    import time

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
    return log


def _unpack_previous(paths: Sequence[str], out_dir: Path, log) -> int:
    """Copy finished video files out of earlier output tars (Kaggle ``Add Input``) into ``out_dir``."""
    import tarfile
    n = 0
    for root in paths:
        root = Path(root)
        tars = [root] if root.is_file() else sorted(root.rglob("*.tar")) if root.exists() else []
        for tp in tars:
            with tarfile.open(tp) as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.name.startswith("live_windows/") and m.name.endswith(".pt"):
                        dest = out_dir / m.name
                        if not dest.exists():
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            with tf.extractfile(m) as src, open(dest, "wb") as fh:
                                fh.write(src.read())
                            n += 1
            log(f"resume: read {tp}")
    return n


def _env() -> Dict:
    import platform
    import decord
    import torch
    import transformers
    return {"python": platform.python_version(), "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "opencv": cv2.__version__, "decord": decord.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def main(argv=None) -> None:
    import argparse
    import json
    import os
    import tarfile
    import time
    from collections import deque
    from concurrent.futures import ThreadPoolExecutor

    import torch

    sys.path.insert(0, str(BACKEND / "training" / "v3" / "extract"))
    from video_io import download_hub_file  # noqa: E402  (training/v3/extract)
    from inference.video_features import SiglipVisionEncoder  # noqa: E402

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window-list", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", required=True)
    ap.add_argument("--shard", default="0/1", help="i/n: this process takes videos i, i+n, ...")
    ap.add_argument("--timing", type=int, default=0, help="only the first N videos of a fixed mixed sample")
    ap.add_argument("--workers", type=int, default=3, help="parallel downloads ahead of the GPU")
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--resume-from", action="append", default=[])
    ap.add_argument("--tar", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prepare-only", action="store_true",
                    help="download the pinned model and build its fp16 vision copy, then exit (run once before shards)")
    a = ap.parse_args(argv)

    t_start = time.time()
    out_dir, tmp_dir = Path(a.out_dir), Path(a.tmp_dir)
    (out_dir / "live_windows").mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    run_id = time.strftime("%Y%m%d_%H%M%S") + f"_shard{a.shard.replace('/', 'of')}"
    log_dir = out_dir / "live_windows" / "_logs" / run_id
    log_dir.mkdir(parents=True, exist_ok=True)
    log = _log_to(log_dir / "run.log")

    wl = json.loads(Path(a.window_list).read_text(encoding="utf-8"))
    meta, items = wl["metadata"], wl["videos"]
    if meta["capture"] != CAPTURE:
        raise SystemExit(f"window list capture settings {meta['capture']} != this code's {CAPTURE}")
    seg_index = meta["segment_index"]
    if a.timing:
        rng = np.random.default_rng(42)
        anom = [it for it in items if it["class_name"] != "NormalVideos"]
        norm = [it for it in items if it["class_name"] == "NormalVideos"]
        items = ([anom[i] for i in sorted(rng.choice(len(anom), a.timing - a.timing // 2, replace=False))]
                 + [norm[i] for i in sorted(rng.choice(len(norm), a.timing // 2, replace=False))])
    i_sh, n_sh = (int(x) for x in a.shard.split("/"))
    items = items[i_sh::n_sh]
    restored = _unpack_previous(a.resume_from, out_dir, log)
    todo = [it for it in items if not (out_dir / "live_windows" / f"{it['video_id']}.pt").exists()]
    log(f"shard {a.shard}: {len(items)} videos, {sum(len(it['starts']) for it in items)} windows; "
        f"{restored} restored from earlier output; {len(todo)} to do")

    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN") or None
    for fname in ("config.json", "model.safetensors"):               # vision_fp16_dir reads them from the cache
        hf_hub_download(meta["model_id"], fname, revision=meta["model_revision"], token=token)
    if a.prepare_only:
        from inference.vision_weights import vision_fp16_dir
        print("prepared", vision_fp16_dir(meta["model_id"], meta["model_revision"]), flush=True)
        return
    t = time.time()
    enc = SiglipVisionEncoder(meta["model_id"], meta["model_revision"], device=a.device)
    log(f"encoder {meta['model_id']}@{meta['model_revision']} ({enc.dtype}) loaded in {time.time() - t:.1f}s")

    def fetch(it):
        return download_hub_file(it["hub_repo"], it["hub_revision"], it["hub_path"],
                                 tmp_dir / Path(it["hub_path"]).name, size=it.get("size"),
                                 sha256=it.get("sha256"), token=token)

    import decord
    decord.bridge.set_bridge("native")
    pool = ThreadPoolExecutor(max(1, a.workers))
    pending = deque()
    nxt = 0
    rows, errors, stopped_early = [], [], False
    for k in range(len(todo)):
        last = None
        while nxt < len(todo) and len(pending) < max(1, a.workers):
            pending.append((todo[nxt], pool.submit(fetch, todo[nxt])))
            nxt += 1
        it, fut = pending.popleft()
        if (time.time() - t_start) / 3600 > a.max_hours:
            stopped_early = True
            log(f"Reached --max-hours {a.max_hours}: stopping cleanly; resume with this output attached")
            break
        vid = it["video_id"]
        try:
            t0 = time.time()
            path = fut.result()
            t_dl = time.time() - t0
            vr = decord.VideoReader(str(path))
            t1 = time.time()
            rec = video_windows(vr, it["starts"], float(it["duration_sec"]), enc, seg_index)
            if enc.device.type == "cuda":
                torch.cuda.synchronize()
            t_win = time.time() - t1
            rec.update({"video_id": vid, "class_name": it["class_name"],
                        "video": {"num_frames": len(vr), "fps": float(vr.get_avg_fps()),
                                  "planned_duration_s": float(it["duration_sec"])},
                        "model_id": meta["model_id"], "model_revision": meta["model_revision"],
                        "segment_index": list(seg_index), "capture": CAPTURE, "version": LIVE_WINDOWS_VERSION})
            del vr
            dest = out_dir / "live_windows" / f"{vid}.pt"
            torch.save(rec, str(dest) + ".part")
            os.replace(str(dest) + ".part", dest)
            row = {"video_id": vid, "windows": int(rec["emb"].shape[0]), "skipped": len(rec["skipped"]),
                   "t_download_wait": round(t_dl, 2), "t_windows": round(t_win, 2),
                   "decoded_duration_s": round(rec["video"]["num_frames"] / max(rec["video"]["fps"], 1e-6), 2)}
            rows.append(row)
            last = row
            log(f"[{k + 1}/{len(todo)}] OK {vid} | {row['windows']} windows ({row['skipped']} skipped) "
                f"in {t_win:.1f}s | wait {t_dl:.1f}s")
        except Exception as exc:                                       # recorded; a resume run retries it
            errors.append({"video_id": vid, "error": f"{type(exc).__name__}: {exc}"})
            last = errors[-1]
            log(f"[{k + 1}/{len(todo)}] ERROR {vid}: {type(exc).__name__}: {exc}")
        finally:
            p = tmp_dir / Path(it["hub_path"]).name
            if p.exists():
                p.unlink()
        with open(log_dir / "windows_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(last) + "\n")
    pool.shutdown(wait=False, cancel_futures=True)

    done = {p.stem for p in (out_dir / "live_windows").glob("*.pt")}
    n_win = sum(r["windows"] for r in rows)
    win_t = sum(r["t_windows"] for r in rows)
    summary = {"run_id": run_id, "shard": a.shard, "mode": f"timing{a.timing}" if a.timing else "full",
               "videos_in_shard": len(items), "videos_done_total": len(done & {it["video_id"] for it in items}),
               "videos_this_run": len(rows), "windows_this_run": n_win, "errors": errors,
               "skipped_windows": sum(r["skipped"] for r in rows), "stopped_early": stopped_early,
               "wall_s": round(time.time() - t_start, 1),
               "s_per_window": round(win_t / n_win, 3) if n_win else None,
               "download_wait_s": round(sum(r["t_download_wait"] for r in rows), 1),
               "capture": CAPTURE, "version": LIVE_WINDOWS_VERSION, "segment_index": list(seg_index),
               "model": f"{meta['model_id']}@{meta['model_revision']}", "encoder_dtype": str(enc.dtype),
               "env": _env()}
    (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"done: {summary['videos_done_total']}/{len(items)} videos of this shard, {n_win} windows this run, "
        f"{len(errors)} errors, {summary['s_per_window']} s per window")
    if a.tar:
        with tarfile.open(a.tar, "w") as tf:
            tf.add(out_dir / "live_windows", arcname="live_windows")
        log(f"wrote {a.tar}")


if __name__ == "__main__":
    main()
