"""
extract_features.py
===================
Phase 2 of VioDetect v3: cache frozen-backbone features for every video.

For each video it samples T=32 segment clips (see ``clip_sampling.py``) and writes
one file per backbone::

    <out-dir>/videomae_base_k400/<video_id>.pt   emb [32, 768] fp16, k400_logits [32, 400] fp16
    <out-dir>/siglip2_base_224/<video_id>.pt     emb [32, 768] fp16 (mean of 4 frames / segment)
    <out-dir>/xclip_b32_zeroshot/<video_id>.pt   seg_logits [32, 14], video_logits [14] (zero-shot)
    <out-dir>/siglip2_base_224_person/<video_id>.pt  (``--backbones siglip_person``, Phase 5 b)
        emb [32, 768] fp16 = SigLIP2-B on a square crop around all detected people (RT-DETR R50),
        same 4 frames / segment as siglip2_base_224; person_boxes [32, 4, 4] (normalised xyxy crop),
        n_persons [32, 4] (0 = no person, full frame encoded)

Every file also stores the sampling metadata (frame count, fps, stride,
segment bounds, clip indices) and the model id + revision.

Sources
-------
* ``--video-list list.json``  items with either ``local_path`` or Hub info
  (``hub_repo``, ``hub_revision``, ``hub_path``, ``size``, ``sha256``). Hub videos
  are downloaded to ``--tmp-dir``, decoded, then deleted (Kaggle streaming mode).
  A ``collection: event_normal_zip`` item is expanded into the zip's videos.
* ``--manifest manifest.json`` the local Phase 1 manifest (videos on D:).

Resumable: videos whose output files already exist are skipped, and
``--resume-from`` dirs/tars (previous Kaggle outputs) are unpacked first.
``--max-hours`` stops cleanly before a Kaggle session limit and still writes
the output tar.

Examples::

    # Kaggle (see backend/training/v3/kaggle/) -- 20-video timing test
    python extract_features.py --video-list video_list.json --timing \\
        --out-dir /tmp/features --tar /kaggle/working/features_v3_timing.tar

    # Local, from the Phase 1 manifest
    venv-v3\\Scripts\\python training\\v3\\extract\\extract_features.py \\
        --manifest training\\v3\\data\\manifest.json --out-dir training\\v3\\features --batch-clips 2
"""

import argparse
import json
import os
import platform
import random
import shutil
import sys
import tarfile
import time
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import clip_sampling as cs  # noqa: E402
from video_io import download_hub_file, open_video, read_frames  # noqa: E402

EXTRACTOR_VERSION = "v3.0"
VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov"}
TIMING_SEED = 42


# ---------------------------------------------------------------------------
# Video list
# ---------------------------------------------------------------------------

def load_items(args) -> List[dict]:
    if args.manifest:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        root = Path(args.manifest).resolve().parent
        return [{**{k: v[k] for k in ("video_id", "class_name", "collection", "anomaly_split")},
                 "local_path": str(root / v["rel_path"])}
                for v in manifest["videos"] if v.get("rel_path") and v.get("probe_ok", True)]
    return json.loads(Path(args.video_list).read_text(encoding="utf-8"))["videos"]


def expand_event_zip(items: List[dict], tmp_dir: Path, token: Optional[str], log) -> List[dict]:
    """Replace the ``event_normal_zip`` placeholder with one item per video in the zip."""
    out = []
    for it in items:
        if it["collection"] != "event_normal_zip":
            out.append(it)
            continue
        zpath = tmp_dir / "archives" / Path(it["hub_path"]).name
        if not zpath.exists():
            log(f"Downloading {it['hub_path']} ({it['size'] / 1e9:.2f} GB) for Event-Recognition Normals...")
            download_hub_file(it["hub_repo"], it["hub_revision"], it["hub_path"], zpath,
                              it.get("size"), it.get("sha256"), token)
        dest_dir = tmp_dir / "event_normal"
        with zipfile.ZipFile(zpath) as zf:
            for info in zf.infolist():
                name = Path(info.filename).name
                if info.is_dir() or Path(name).suffix.lower() not in VIDEO_EXTS:
                    continue
                dest = dest_dir / name
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(info) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                stem = name.rsplit(".", 1)[0]
                out.append({"video_id": f"event_normal__{stem}", "class_name": "NormalVideos",
                            "collection": "event_normal", "anomaly_split": None,
                            "local_path": str(dest), "keep_local": True})
    return out


def timing_sample(items: List[dict], n: int) -> List[dict]:
    """Deterministic, stratified sample: 1 per crime class + Normal videos of both kinds."""
    rng = random.Random(TIMING_SEED)
    by_class: Dict[str, List[dict]] = {}
    for it in items:
        if it["collection"] in ("anomaly",):
            by_class.setdefault(it["class_name"], []).append(it)
    chosen = [rng.choice(sorted(v, key=lambda x: x["video_id"])) for _, v in sorted(by_class.items())]
    test_n = [it for it in items if it["collection"] == "test_normal"]
    train_n = [it for it in items if it["collection"] == "train_normal"]
    rest = n - len(chosen)
    chosen += rng.sample(sorted(test_n, key=lambda x: x["video_id"]), min(len(test_n), (rest + 1) // 2))
    chosen += rng.sample(sorted(train_n, key=lambda x: x["video_id"]), min(len(train_n), rest // 2))
    return chosen[:n]


# ---------------------------------------------------------------------------
# Loading (runs in DataLoader workers: download + decode overlap with the GPU)
# ---------------------------------------------------------------------------

class VideoDataset:
    def __init__(self, items: List[dict], tmp_dir: Path, token: Optional[str]) -> None:
        self.items, self.tmp_dir, self.token = items, tmp_dir, token

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        it = self.items[i]
        rec = {"item": it, "error": None, "t_download": 0.0, "t_decode": 0.0, "bytes": 0}
        path, downloaded = None, False
        try:
            t0 = time.time()
            if it.get("local_path"):
                path = Path(it["local_path"])
            else:
                path = self.tmp_dir / "videos" / f"{it['video_id']}{Path(it['hub_path']).suffix}"
                download_hub_file(it["hub_repo"], it["hub_revision"], it["hub_path"], path,
                                  it.get("size"), it.get("sha256"), self.token)
                downloaded = True
            rec["bytes"] = path.stat().st_size
            rec["t_download"] = time.time() - t0

            t1 = time.time()
            n, fps = open_video(path)
            s = cs.all_needed_indices(n, fps)
            frames, backend = read_frames(path, s["unique"])
            rec.update(frames=frames, sampling=s, num_frames=n, fps=fps, decode_backend=backend,
                       t_decode=time.time() - t1)
        except Exception as exc:  # recorded, the run continues
            rec["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            if downloaded and path is not None and path.exists():
                path.unlink()
        return rec


def _identity(x):
    return x


def preprocess_chunked(frames: np.ndarray, rows: np.ndarray, fn, device, dtype, chunk: int = 64):
    """
    Upload + preprocess ``frames[rows]`` in chunks. Every frame is resized and normalised
    independently, so the result equals one big batch, but peak GPU memory stays small
    (a whole video at float32 needs ~1.4 GB, too much for a 2 GB laptop GPU).
    """
    import backbones as bb
    import torch
    out = []
    for b in range(0, len(rows), chunk):
        x01 = bb.frames_to_tensor(frames[rows[b:b + chunk]], device)
        out.append(fn(x01).to(dtype))
        del x01
    return torch.cat(out)


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def out_paths(out_dir: Path, video_id: str, keys: List[str]) -> Dict[str, Path]:
    import backbones as bb
    return {k: out_dir / bb.MODELS[k]["dir"] / f"{video_id}.pt" for k in keys}


def unpack_previous(resume_from: List[str], out_dir: Path, log, dirs: Optional[set] = None) -> int:
    """
    Copy earlier outputs (dirs or features_v3*.tar, searched recursively) into out_dir.
    Only backbone folders in ``dirs`` are taken (None = all).
    """
    added = 0
    for root in map(Path, resume_from):
        if not root.exists():
            continue
        tars = [root] if root.is_file() else sorted(root.rglob("features_v3*.tar"))
        for tp in tars:
            with tarfile.open(tp) as tf:
                for m in tf.getmembers():
                    if not (m.isfile() and m.name.endswith(".pt") and m.name.startswith("features/")):
                        continue
                    if dirs is not None and m.name.split("/")[1] not in dirs:
                        continue
                    dest = out_dir / m.name[len("features/"):]
                    if dest.exists():
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tf.extractfile(m) as src, open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)
                    added += 1
            log(f"Resumed from {tp}")
        if root.is_dir():
            for p in root.rglob("*.pt"):
                rel = p.relative_to(root)
                if rel.parts[0] == "features":
                    rel = Path(*rel.parts[1:])
                dest = out_dir / rel
                if dirs is not None and rel.parts[0] not in dirs:
                    continue
                if not dest.exists() and len(rel.parts) == 2:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(p, dest)
                    added += 1
    return added


def save_atomic(obj, path: Path) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_tar(out_dir: Path, tar_path: Path, log_dir: Path) -> None:
    tar_path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "w") as tf:
        for p in sorted(out_dir.rglob("*.pt")):
            tf.add(p, arcname=f"features/{p.relative_to(out_dir).as_posix()}")
        for p in sorted(log_dir.glob("*")):
            tf.add(p, arcname=f"features/_logs/{log_dir.name}/{p.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video-list")
    src.add_argument("--manifest")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tmp-dir", default=None, help="download/extract scratch dir (default: <out-dir>/../_tmp)")
    ap.add_argument("--backbones", default="videomae,siglip,xclip")
    ap.add_argument("--timing", action="store_true", help="20-video timing test + extrapolation")
    ap.add_argument("--timing-n", type=int, default=20)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only-ids", default=None, help="comma-separated video_ids")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch-clips", type=int, default=8)
    ap.add_argument("--batch-images", type=int, default=64, help="SigLIP images per GPU batch")
    ap.add_argument("--shard", default=None, help="i/n: process every n-th video starting at i (one GPU each)")
    ap.add_argument("--max-hours", type=float, default=11.0)
    ap.add_argument("--resume-from", action="append", default=[])
    ap.add_argument("--tar", default=None, help="write all outputs + logs to this tar at the end")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    tmp_dir = Path(args.tmp_dir) if args.tmp_dir else out_dir.parent / "_tmp"
    run_id = (datetime.now().strftime("%Y%m%d_%H%M%S") + ("_timing" if args.timing else "")
              + (f"_shard{args.shard.replace('/', 'of')}" if args.shard else ""))
    log_dir = out_dir.parent / "_logs" / run_id
    for d in (out_dir, tmp_dir, log_dir):
        d.mkdir(parents=True, exist_ok=True)
    log_file = open(log_dir / "run.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{datetime.now():%H:%M:%S} {msg}"
        print(line, flush=True)
        log_file.write(line + "\n")
        log_file.flush()

    import torch
    import transformers
    import backbones as bb

    keys = [k.strip() for k in args.backbones.split(",") if k.strip()]
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    token = os.environ.get("HF_TOKEN") or None
    env = {"python": platform.python_version(), "torch": torch.__version__,
           "transformers": transformers.__version__, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "cpus": os.cpu_count(), "extractor_version": EXTRACTOR_VERSION, "backbones": keys,
           "models": {k: bb.MODELS[k] for k in keys}, "hf_token": bool(token)}
    log(f"Environment: {json.dumps(env)}")

    added = unpack_previous(args.resume_from, out_dir, log, {bb.MODELS[k]["dir"] for k in keys})
    if added:
        log(f"Unpacked {added} feature files from previous runs.")

    items = load_items(args)
    if args.only_ids:
        wanted = set(args.only_ids.split(","))
        items = [it for it in items if it["video_id"] in wanted]
    if args.timing:
        items = timing_sample([it for it in items if it["collection"] != "event_normal_zip"], args.timing_n)
    else:
        items = expand_event_zip(items, tmp_dir, token, log)
    if args.limit:
        items = items[: args.limit]
    if args.shard:
        i, n = map(int, args.shard.split("/"))
        items = items[i::n]
        log(f"Shard {i}/{n}: {len(items)} videos")

    todo = [it for it in items if not all(p.exists() for p in out_paths(out_dir, it["video_id"], keys).values())]
    log(f"Videos: {len(items)} selected, {len(items) - len(todo)} already done, {len(todo)} to process.")

    t_load = time.time()
    encoders = {k: bb.build_encoder(k, device, dtype) for k in keys}
    log(f"Models loaded in {time.time() - t_load:.1f}s")

    from torch.utils.data import DataLoader
    loader = DataLoader(VideoDataset(todo, tmp_dir, token), batch_size=None, shuffle=False,
                        num_workers=args.workers, collate_fn=_identity,
                        prefetch_factor=2 if args.workers > 0 else None,
                        persistent_workers=False)

    jsonl = open(log_dir / "extraction_log.jsonl", "a", encoding="utf-8")
    run_start = time.time()
    n_ok = n_err = 0
    sanity = []
    stopped_early = False

    for rec in loader:
        it = rec["item"]
        entry = {"video_id": it["video_id"], "class_name": it["class_name"], "collection": it["collection"],
                 "bytes": rec["bytes"], "t_download": round(rec["t_download"], 3),
                 "t_decode": round(rec["t_decode"], 3)}
        if rec["error"]:
            n_err += 1
            entry.update(status="error", error=rec["error"])
            log(f"[{n_ok + n_err}/{len(todo)}] ERROR {it['video_id']}: {rec['error']}")
            jsonl.write(json.dumps(entry) + "\n"); jsonl.flush()
            continue

        s = rec["sampling"]
        pos_clip = np.searchsorted(s["unique"], s["clip_idx"])        # [T, 16] -> rows of `frames`
        pos_video = np.searchsorted(s["unique"], s["video_idx"])       # [8]
        meta = {"video_id": it["video_id"], "class_name": it["class_name"], "collection": it["collection"],
                "num_frames": rec["num_frames"], "fps": rec["fps"], "stride": s["stride"],
                "segment_bounds": torch.from_numpy(s["segment_bounds"]).int(),
                "clip_idx": torch.from_numpy(s["clip_idx"]).int(),
                "decode_backend": rec["decode_backend"], "extractor_version": EXTRACTOR_VERSION}

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu0 = time.time()
        timings = {}
        frames = rec["frames"]                                          # uint8 [U, H, W, 3] (CPU)
        results: Dict[str, dict] = {}

        kinds = {k: bb.MODELS[k]["kind"] for k in keys}
        xv = None
        if {"videomae", "xclip"} & set(kinds.values()):
            xv = preprocess_chunked(frames, np.arange(len(frames)), bb.preprocess_videomae,
                                    device, dtype)                      # [U, 3, 224, 224]
        for k in keys:
            t = time.time()
            if kinds[k] == "videomae":
                clips = xv[torch.from_numpy(pos_clip).to(device)]      # [T, 16, 3, 224, 224]
                embs, logits = [], []
                for b in range(0, clips.shape[0], args.batch_clips):
                    o = encoders[k](clips[b:b + args.batch_clips])
                    embs.append(o["emb"].float()); logits.append(o["k400_logits"].float())
                results[k] = {"emb": torch.cat(embs).half().cpu(), "k400_logits": torch.cat(logits).half().cpu()}
                del clips
            elif kinds[k] == "xclip":
                sub = cs.sub_positions(cs.CLIP_LEN, cs.XCLIP_FRAMES_PER_CLIP)
                xc = xv[torch.from_numpy(pos_clip[:, sub]).to(device)]  # [T, 8, 3, 224, 224]
                seg = [encoders[k](xc[b:b + args.batch_clips]).float() for b in range(0, xc.shape[0], args.batch_clips)]
                vid = encoders[k](xv[torch.from_numpy(pos_video).to(device)].unsqueeze(0)).float()
                results[k] = {"seg_logits": torch.cat(seg).cpu(), "video_logits": vid[0].cpu(),
                              "prompts": encoders[k].prompts, "class_names": bb.CLASS_NAMES}
                del xc
            elif kinds[k] == "siglip_person":                           # detector -> person crop -> SigLIP
                sub = cs.sub_positions(cs.CLIP_LEN, cs.SIGLIP_FRAMES_PER_CLIP)
                rows = pos_clip[:, sub].reshape(-1)                      # same frames as the siglip kind
                embs, boxes, npers = [], [], []
                for b in range(0, len(rows), args.batch_images):
                    o = encoders[k](bb.frames_to_tensor(frames[rows[b:b + args.batch_images]], device))
                    embs.append(o["emb"].float()); boxes.append(o["boxes"].float()); npers.append(o["n_persons"])
                F_ = cs.SIGLIP_FRAMES_PER_CLIP
                cfg_k = bb.MODELS[k]
                results[k] = {"emb": torch.cat(embs).view(cs.NUM_SEGMENTS, F_, -1).mean(1).half().cpu(),
                              "person_boxes": torch.cat(boxes).view(cs.NUM_SEGMENTS, F_, 4).half().cpu(),
                              "n_persons": torch.cat(npers).view(cs.NUM_SEGMENTS, F_).short().cpu(),
                              "detector_id": cfg_k["detector"]["id"],
                              "detector_revision": cfg_k["detector"]["revision"],
                              "person_threshold": cfg_k["person_threshold"], "margin": cfg_k["margin"],
                              "min_side": cfg_k["min_side"]}
            else:                                                        # siglip kind
                sub = cs.sub_positions(cs.CLIP_LEN, cs.SIGLIP_FRAMES_PER_CLIP)
                size = encoders[k].image_size
                imgs = preprocess_chunked(frames, pos_clip[:, sub].reshape(-1),
                                          lambda z: bb.preprocess_siglip(z, size), device, dtype)  # [T*4, 3, S, S]
                feats = torch.cat([encoders[k](imgs[b:b + args.batch_images]).float()
                                   for b in range(0, imgs.shape[0], args.batch_images)])
                results[k] = {"emb": feats.view(cs.NUM_SEGMENTS, cs.SIGLIP_FRAMES_PER_CLIP, -1).mean(1).half().cpu()}
                del imgs
            timings[k] = time.time() - t
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gpu = time.time() - t_gpu0
        del frames, xv

        for k, path in out_paths(out_dir, it["video_id"], keys).items():
            save_atomic({**meta, "backbone": k, "model_id": bb.MODELS[k]["id"],
                         "model_revision": bb.MODELS[k]["revision"], **results[k]}, path)

        n_ok += 1
        entry.update(status="ok", num_frames=rec["num_frames"], fps=round(rec["fps"], 3),
                     decode_backend=rec["decode_backend"], t_gpu=round(t_gpu, 3),
                     t_gpu_by_backbone={k: round(v, 3) for k, v in timings.items()})
        jsonl.write(json.dumps(entry) + "\n"); jsonl.flush()

        if args.timing:
            top_k400 = None
            vm = next((k for k in keys if bb.MODELS[k]["kind"] == "videomae"), None)
            if vm:
                mean_logits = results[vm]["k400_logits"].float().mean(0)
                top_k400 = [encoders[vm].id2label[int(i)] for i in mean_logits.topk(3).indices]
            xclip_pred = None
            if "xclip" in results:
                xclip_pred = bb.CLASS_NAMES[int(results["xclip"]["seg_logits"].mean(0).argmax())]
            person = next((k for k in keys if bb.MODELS[k]["kind"] == "siglip_person"), None)
            sanity.append({"video_id": it["video_id"], "class": it["class_name"],
                           "videomae_k400_top3": top_k400, "xclip_zero_shot": xclip_pred,
                           "frames_with_person": (float((results[person]["n_persons"] > 0).float().mean())
                                                  if person else None)})

        elapsed = time.time() - run_start
        rate = n_ok / elapsed if elapsed else 0
        log(f"[{n_ok + n_err}/{len(todo)}] OK {it['video_id']} | {rec['bytes'] / 1e6:.0f} MB "
            f"dl {rec['t_download']:.1f}s dec {rec['t_decode']:.1f}s gpu {t_gpu:.2f}s | "
            f"{rate * 3600:.0f} videos/h | ETA {(len(todo) - n_ok - n_err) / rate / 60 if rate else float('nan'):.0f} min")

        if elapsed / 3600 > args.max_hours:
            log(f"Reached --max-hours={args.max_hours}; stopping cleanly. Re-run with this output attached to resume.")
            stopped_early = True
            break

    total = time.time() - run_start
    summary = {"run_id": run_id, "env": env, "selected": len(items), "processed_ok": n_ok, "errors": n_err,
               "stopped_early": stopped_early, "wall_seconds": round(total, 1),
               "max_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / 1e6) if device.type == "cuda" else None,
               "done_total": sum(all(p.exists() for p in out_paths(out_dir, it["video_id"], keys).values())
                                 for it in items)}
    if args.timing:
        summary["timing"] = timing_report(log_dir / "extraction_log.jsonl", args, total, n_ok)
        summary["sanity"] = sanity
        for row in sanity:
            log(f"  sanity {row['class']:<13} k400={row['videomae_k400_top3']} xclip={row['xclip_zero_shot']}")
    (log_dir / "run_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    log(f"Summary: {json.dumps({k: v for k, v in summary.items() if k not in ('env', 'sanity')}, indent=1)}")
    jsonl.close()
    log_file.close()

    if args.tar:
        write_tar(out_dir, Path(args.tar), log_dir)
        print(f"Wrote {args.tar} ({Path(args.tar).stat().st_size / 1e6:.1f} MB)", flush=True)


def timing_report(jsonl_path: Path, args, wall: float, n_ok: int) -> dict:
    """Measured per-stage timings from this run + an extrapolation to the full video list."""
    rows = [json.loads(l) for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        return {"error": "no successful videos"}
    size = np.array([r["bytes"] for r in ok], dtype=float)
    load = np.array([r["t_download"] + r["t_decode"] for r in ok])
    gpu = np.array([r["t_gpu"] for r in ok])
    # Worker time (download + decode) grows with file size: fit load = a + b * bytes.
    A = np.vstack([np.ones_like(size), size]).T
    (a, b), *_ = np.linalg.lstsq(A, load, rcond=None)
    a, b = max(a, 0.0), max(b, 0.0)

    full = json.loads(Path(args.video_list).read_text(encoding="utf-8"))["videos"] if args.video_list else []
    full_sizes = np.array([v.get("size") or 0 for v in full if v["collection"] != "event_normal_zip"], dtype=float)
    zip_items = [v for v in full if v["collection"] == "event_normal_zip"]
    workers = max(1, args.workers)
    per_video = np.maximum(gpu.mean(), (a + b * full_sizes) / workers)
    est_hours = per_video.sum() / 3600
    return {
        "videos_measured": len(ok),
        "wall_seconds_this_run": round(wall, 1),
        "measured_videos_per_hour_this_run": round(n_ok / wall * 3600, 1) if wall else None,
        "download_s": _describe([r["t_download"] for r in ok]),
        "decode_s": _describe([r["t_decode"] for r in ok]),
        "gpu_s": _describe(list(gpu)),
        "gpu_s_by_backbone": {k: _describe([r["t_gpu_by_backbone"][k] for r in ok])
                              for k in ok[0]["t_gpu_by_backbone"]},
        "mb_per_s_download": round(size.sum() / 1e6 / max(sum(r["t_download"] for r in ok), 1e-9), 1),
        "fit_worker_seconds": {"a_const": round(a, 3), "b_per_GB": round(b * 1e9, 2)},
        "full_run_videos_excluding_zip": int(len(full_sizes)),
        "full_run_has_event_normal_zip": bool(zip_items),
        "full_run_GB": round(full_sizes.sum() / 1e9, 2),
        "estimated_full_run_hours": round(est_hours, 2),
        "estimated_full_run_hours_2_gpu_shards": round(est_hours / 2, 2),
        "estimate_note": ("ESTIMATE, not a measurement: sum over all videos of max(mean GPU time, "
                          f"(a + b*size)/{workers} workers), excluding model loading and the "
                          "Event-Recognition Normal zip (1.07 GB)."),
    }


def _describe(v: List[float]) -> dict:
    a = np.array(v, dtype=float)
    return {"mean": round(float(a.mean()), 3), "median": round(float(np.median(a)), 3),
            "min": round(float(a.min()), 3), "max": round(float(a.max()), 3), "sum": round(float(a.sum()), 1)}


if __name__ == "__main__":
    main()
