"""
parity_check.py  (Phase 7.2)
============================
Local video -> features -> head, compared with the Kaggle-extracted features for the same videos, plus
real wall-clock times on this machine.

For ``--n`` Anomaly_Test videos (fixed, stratified selection, seed 0) and each mode:

* features: cosine between the local segment embeddings and the cached ``features/<backbone>/<id>.pt``
  embeddings at the bundle's segment positions;
* head: top-1 agreement, max |delta p| (ensemble probabilities) and decision agreement, local vs cached;
* time per video: decode, encode, head and total (model loading reported separately), peak GPU memory.

Modes run one after another in one process (one GPU job). Writes ``--out`` (JSON).

    venv-v3\\Scripts\\python -m inference.parity_check --n 20 --out training\\v3\\logs\\p72_parity.json
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

from training.v3.common.env import V3_DIR, setup_env  # noqa: E402

setup_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from inference.bundles import MODES  # noqa: E402
from inference.heads import HeadEnsemble  # noqa: E402
from inference.video_features import SiglipVisionEncoder, extract_segments  # noqa: E402
from training.v3.head.features import BACKBONE_DIRS  # noqa: E402


def select_videos(n: int, seed: int = 0) -> list:
    man = {v["video_id"]: v for v in json.loads((V3_DIR / "data" / "manifest.json").read_text(encoding="utf-8"))["videos"]}
    spec = MODES["accurate"]
    test = json.loads((V3_DIR / "runs" / spec["run"] / spec["split"] / "split.json").read_text(encoding="utf-8"))["test"]
    rng = np.random.default_rng(seed)
    by_class = {}
    for vid in sorted(test):
        by_class.setdefault(man[vid]["class_name"], []).append(vid)
    picked = [rng.choice(v) for c, v in sorted(by_class.items())]           # one per class first
    rest = [v for v in sorted(test) if v not in picked]
    picked += list(rng.choice(rest, size=max(0, n - len(picked)), replace=False))
    return [man[v] for v in picked[:n]]


def stats(v):
    v = np.asarray(v, dtype=float)
    return {"mean": round(float(v.mean()), 3), "median": round(float(np.median(v)), 3),
            "min": round(float(v.min()), 3), "max": round(float(v.max()), 3)}


def run_mode(mode: str, videos: list, device: str, log) -> dict:
    ens = HeadEnsemble.for_mode(mode, device=device)
    man = ens.manifest
    (bkey, contract), = man["feature_contract"].items()
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    enc = SiglipVisionEncoder(contract["model_id"], contract["model_revision"], device=device)
    log(f"{mode}: {contract['model_id']} vision tower loaded in {enc.load_seconds:.1f}s "
        f"({sum(p.numel() for p in enc.model.parameters()) / 1e6:.0f} M params, {enc.dtype})")
    warm = extract_segments(V3_DIR / "data" / videos[0]["rel_path"], enc, man["segment_index"])    # warm-up, not timed
    del warm

    rows = []
    for v in videos:
        t0 = time.time()
        f = extract_segments(V3_DIR / "data" / v["rel_path"], enc, man["segment_index"])
        t1 = time.time()
        pred_local = ens.predict(f["emb"][None])
        a_local = ens.answer(pred_local, 0, segment_bounds=f["segment_bounds"], fps=f["fps"])
        t_head = time.time() - t1
        total = time.time() - t0

        cached = torch.load(V3_DIR / "features" / BACKBONE_DIRS[bkey] / f"{v['video_id']}.pt", map_location="cpu",
                            weights_only=True)
        same_layout = (cached["num_frames"] == f["num_frames"] and abs(float(cached["fps"]) - f["fps"]) < 1e-3
                       and np.array_equal(cached["segment_bounds"].numpy(), f["segment_bounds"]))
        emb_c = cached["emb"].float()[man["segment_index"]]
        cos = F.cosine_similarity(f["emb"], emb_c, dim=1).numpy()
        pred_c = ens.predict(emb_c[None])
        a_c = ens.answer(pred_c, 0)
        rows.append({
            "video_id": v["video_id"], "class": v["class_name"], "duration_s": v["duration_sec"],
            "resolution": f"{v['width']}x{v['height']}", "same_sampling": bool(same_layout),
            "cos_min": float(cos.min()), "cos_mean": float(cos.mean()),
            "top1_local": a_local["top3"][0]["class"], "top1_cached": a_c["top3"][0]["class"],
            "max_abs_dp": float(np.abs(pred_local["probs"] - pred_c["probs"]).max()),
            "decision_local": [a_local["decision"]["tier"], a_local["decision"]["label"]],
            "decision_cached": [a_c["decision"]["tier"], a_c["decision"]["label"]],
            "p_anomalous_local": a_local["binary"]["p_anomalous"], "p_anomalous_cached": a_c["binary"]["p_anomalous"],
            "t_decode": f["timing_s"]["decode"], "t_encode": f["timing_s"]["encode"], "t_head": t_head,
            "t_total": total})
        r = rows[-1]
        log(f"  {mode} {v['video_id']:<26} {r['duration_s']:7.1f}s video | total {total:6.2f}s "
            f"(decode {r['t_decode']:.2f}, encode {r['t_encode']:.2f}) | cos min {r['cos_min']:.4f} | "
            f"top1 {r['top1_local']}/{r['top1_cached']} | max|dp| {r['max_abs_dp']:.4f}")

    out = {
        "mode": mode, "backbone": f"{contract['model_id']}@{contract['model_revision']}",
        "segments": man["segments"], "dtype": str(enc.dtype), "model_load_s": round(enc.load_seconds, 1),
        "peak_gpu_mem_mb": (round(torch.cuda.max_memory_allocated() / 2**20) if device == "cuda" else None),
        "n": len(rows),
        "same_sampling": sum(r["same_sampling"] for r in rows),
        "cosine_min_over_all_segments": round(min(r["cos_min"] for r in rows), 5),
        "cosine_mean": round(float(np.mean([r["cos_mean"] for r in rows])), 5),
        "top1_agree": sum(r["top1_local"] == r["top1_cached"] for r in rows),
        "decision_agree": sum(r["decision_local"] == r["decision_cached"] for r in rows),
        "max_abs_dp": round(max(r["max_abs_dp"] for r in rows), 5),
        "max_abs_dp_anomalous": round(max(abs(r["p_anomalous_local"] - r["p_anomalous_cached"]) for r in rows), 5),
        "time_s": {k: stats([r[k] for r in rows]) for k in ("t_total", "t_decode", "t_encode", "t_head")},
        "videos": rows,
    }
    del enc, ens
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--modes", default="fast,accurate")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    def log(msg):
        print(time.strftime("%H:%M:%S"), msg, flush=True)

    videos = select_videos(a.n)
    log(f"{len(videos)} videos: {', '.join(v['video_id'] for v in videos)}")
    env = {"torch": torch.__version__, "device": a.device,
           "gpu": torch.cuda.get_device_name(0) if a.device == "cuda" else None}
    res = {"env": env, "videos": [v["video_id"] for v in videos], "modes": {}}
    for mode in a.modes.split(","):
        res["modes"][mode] = run_mode(mode, videos, a.device, log)
        Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf-8")
        m = res["modes"][mode]
        log(f"{mode} SUMMARY: cos min {m['cosine_min_over_all_segments']} mean {m['cosine_mean']} | top1 "
            f"{m['top1_agree']}/{m['n']} | decision {m['decision_agree']}/{m['n']} | max|dp| {m['max_abs_dp']} | "
            f"total median {m['time_s']['t_total']['median']}s max {m['time_s']['t_total']['max']}s | "
            f"load {m['model_load_s']}s | peak GPU {m['peak_gpu_mem_mb']} MB")
    log("ALL DONE")


if __name__ == "__main__":
    main()
