r"""
live_timing.py  (Phase 9.1)
===========================
Server-side time of one live tick on this machine's GPU, measured with recorded frames (no camera, no database,
no alerts): 16-s windows from local Anomaly_Test videos, sampled at 8 fps, 320x240 JPEG quality 85, exactly what
the browser will send. One untimed warm-up tick, then the timed ticks.

The p values are printed for information only: a 16-s window is not the whole-video setting the threshold was
fitted on (docs/v3_phase9_live_plan.md, caveat C), so they are not an accuracy measurement.

    cd backend
    venv-v3\Scripts\python -m inference.live_timing --ticks 20 --out training\v3\logs\p91_live_timing.json
"""
import argparse
import csv
import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from services.v3_engine import V3Engine

V3 = Path(__file__).resolve().parents[1] / "training" / "v3"
FPS, WINDOW_S, QUALITY = 8.0, 16.0, 85


def windows(n_videos: int, seed: int = 0):
    rows = [r for r in csv.DictReader(open(V3 / "data" / "manifest.csv", encoding="utf-8"))
            if r["anomaly_split"] == "test" and float(r["duration_sec"] or 0) >= WINDOW_S + 2
            and (V3 / "data" / r["rel_path"]).exists()]
    rng = np.random.default_rng(seed)
    by_class = {}
    for r in rows:
        by_class.setdefault(r["class_name"], []).append(r)
    picked = [rng.choice(v) for _, v in sorted(by_class.items())]          # one per class first
    rest = [r for r in rows if r not in picked]
    picked += list(rng.choice(rest, size=max(0, n_videos - len(picked)), replace=False)) if rest else []
    return picked[:n_videos]


def window_jpegs(path: Path, start_s: float):
    import decord
    vr = decord.VideoReader(str(path))
    fps = vr.get_avg_fps() or 30.0
    times = start_s + np.arange(int(WINDOW_S * FPS)) / FPS
    idx = np.clip(np.round(times * fps).astype(int), 0, len(vr) - 1)
    frames = vr.get_batch(list(idx)).asnumpy()
    blobs = []
    for f in frames:
        f = cv2.resize(f, (320, 240), interpolation=cv2.INTER_AREA) if f.shape[:2] != (240, 320) else f
        ok, b = cv2.imencode(".jpg", cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, QUALITY])
        blobs.append(b.tobytes())
    stamps = (1_700_000_000_000 + times * 1000).tolist()
    return blobs, stamps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ticks", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    vids = windows(a.ticks + 1)
    t = time.time()
    eng = V3Engine(preload=("fast",))
    load_s = round(time.time() - t, 1)
    rows = []
    for i, r in enumerate(vids):
        dur = float(r["duration_sec"])
        start = max(0.0, dur / 2 - WINDOW_S / 2)                            # middle of the video
        blobs, stamps = window_jpegs(V3 / "data" / r["rel_path"], start)
        ans = eng.analyze_live(blobs, stamps)
        row = {"video_id": r["video_id"], "class": r["class_name"], "window_start_s": round(start, 1),
               "jpeg_kb_total": round(sum(map(len, blobs)) / 1024, 1), "frames": len(blobs),
               "p_anomalous": round(ans["binary"]["p_anomalous"], 3), "flagged": ans["binary"]["violent"],
               "timing_s": ans["timing_s"], "warmup": i == 0}
        rows.append(row)
        print(json.dumps(row), flush=True)
    timed = [r for r in rows if not r["warmup"]]
    def stat(k):
        v = [r["timing_s"][k] for r in timed]
        return {"median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3)}
    summary = {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
               "fast_load_s": load_s, "ticks_timed": len(timed),
               "server_s": {k: stat(k) for k in ("decode", "features", "head", "total")},
               "jpeg_kb_per_tick_median": statistics.median(r["jpeg_kb_total"] for r in timed),
               "gpu_memory": eng.gpu_memory()}
    print(json.dumps(summary, indent=1))
    Path(a.out).write_text(json.dumps({"summary": summary, "ticks": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
