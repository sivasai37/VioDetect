r"""
fit_live.py  (Phase 9.4b)
=========================
The live flag threshold, fitted stream-style on 16-s windows of **validation videos only** (decision 2026-12-08).

Data: the window features the Kaggle notebook extracts with ``inference/live_windows.py`` for the final protocol's
1,102 validation videos (808 anomalous, 294 normal); each video is covered by 16-s windows at most 15 s apart, as
listed in ``training/v3/kaggle/live_window_list.json``. Anomaly_Test is not used here (it is used once, in 9.5).

Scoring (the 7.3 out-of-fold method, ``inference/fit_binary.py``): every window of a video is scored by the one
ensemble member that did not train on that video; p_anomalous = 1 - p_cal(NormalVideos) with the fast bundle's
temperature.

Fit: UCF-Crime train/validation labels are per video, so windows are never labelled. An anomalous video is
**caught** if at least one of its windows has p >= t. t = the highest threshold that catches >= 95 % of the
anomalous validation videos (the fast-mode target). Normal videos: flagged windows / all windows (= false alarms
per tick) and per hour at the 15-s interval (240 ticks per hour).

Steps (after the Kaggle output is unpacked into ``training/v3/features/live_windows/``)::

    venv-v3\Scripts\python -m inference.fit_live verify                                       (CPU)
    venv-v3\Scripts\python -m inference.fit_live parity --n 20 --out training\v3\logs\p94b_parity.json   (GPU)
    venv-v3\Scripts\python -m inference.fit_live fit --out training\v3\logs\p94b_fit.json     (CPU)
    venv-v3\Scripts\python -m inference.fit_live apply --fit training\v3\logs\p94b_fit.json   (only after approval)
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Sequence

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402

from inference import live_windows as lw  # noqa: E402
from inference.bundles import MODES, bundle_dir, read_manifest  # noqa: E402
from inference.fit_binary import p_anomalous, threshold_for_recall  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402

NORMAL_CLASS = "NormalVideos"
WINDOW_LIST = V3_DIR / "kaggle" / "live_window_list.json"
FEATURES = V3_DIR / "features" / "live_windows"
TARGETS = (0.90, 0.95, 0.98)
CHOSEN = "0.95"                                    # same target recall as fast mode (Phase 7.3)
TICKS_PER_HOUR = 3600.0 / lw.INTERVAL_S            # 240 at the default 15-s interval
COOLDOWN_S = 60.0                                  # one incident per camera per 60 s (Phase 9 decision)


def fast_split_dir() -> Path:
    spec = MODES["fast"]
    return V3_DIR / "runs" / spec["run"] / spec["split"]


def load_list(path: Path = WINDOW_LIST) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _load(path: Path) -> dict:
    import torch
    return torch.load(path, map_location="cpu", weights_only=True)


# ---------------------------------------------------------------------------------------------------- verify
def verify(features_dir: Path = FEATURES, window_list: Optional[dict] = None) -> dict:
    """Counts, shapes and settings of the unpacked window features against the window list."""
    wl = window_list or load_list()
    meta = wl["metadata"]
    k, D = len(meta["segment_index"]), meta["dim"]
    res = {"videos_expected": len(wl["videos"]), "videos_found": 0, "missing": [], "bad": [],
           "windows_expected": 0, "windows_found": 0, "skipped": [], "frames_not_128": 0,
           "max_gap_s": 0.0, "duration_mismatch_over_1s": [], "groups": {}}
    gap_limit = 0.125 + 1e-3
    for v in wl["videos"]:
        vid = v["video_id"]
        res["windows_expected"] += len(v["starts"])
        p = Path(features_dir) / f"{vid}.pt"
        if not p.exists():
            res["missing"].append(vid)
            continue
        rec = _load(p)
        res["videos_found"] += 1
        problems = []
        if (rec["model_id"], rec["model_revision"]) != (meta["model_id"], meta["model_revision"]):
            problems.append("model")
        if list(rec["segment_index"]) != list(meta["segment_index"]):
            problems.append("segment_index")
        if rec["capture"] != lw.CAPTURE:
            problems.append("capture settings")
        W = int(rec["emb"].shape[0])
        kept = [round(float(s), 3) for s in rec["starts"].tolist()]
        sk = [round(float(s["start"]), 3) for s in rec["skipped"]]
        if sorted(kept + sk) != [round(float(s), 3) for s in v["starts"]]:
            problems.append("window starts differ from the list")
        if tuple(rec["emb"].shape[1:]) != (k, D) or len(kept) != W:
            problems.append(f"shape {tuple(rec['emb'].shape)}")
        elif W and not bool(rec["emb"].float().isfinite().all()):
            problems.append("non-finite values")
        if W and float(rec["max_gap_s"].max()) > gap_limit:
            problems.append(f"max_gap_s {float(rec['max_gap_s'].max()):.3f}")
        res["windows_found"] += W
        res["skipped"] += [{"video_id": vid, **s} for s in rec["skipped"]]
        res["frames_not_128"] += int((rec["frames"] != 128).sum())
        res["max_gap_s"] = max(res["max_gap_s"], float(rec["max_gap_s"].max()) if W else 0.0)
        decoded = rec["video"]["num_frames"] / max(rec["video"]["fps"], 1e-6)
        if abs(decoded - float(v["duration_sec"])) > 1.0:
            res["duration_mismatch_over_1s"].append({"video_id": vid, "list_s": v["duration_sec"],
                                                     "decoded_s": round(decoded, 2)})
        g = "normal" if v["class_name"] == NORMAL_CLASS else "anomalous"
        gs = res["groups"].setdefault(g, {"videos": 0, "windows": 0})
        gs["videos"] += 1
        gs["windows"] += W
        if problems:
            res["bad"].append({"video_id": vid, "problems": problems})
    res["max_gap_s"] = round(res["max_gap_s"], 4)
    res["ok"] = not res["missing"] and not res["bad"]
    return res


# ---------------------------------------------------------------------------------------------------- scoring
class OOFScorer:
    """The 4 fast-run members; ``score(vid, emb)`` uses the member that did not train on ``vid``."""

    def __init__(self, split_dir: Optional[Path] = None, device: str = "cpu") -> None:
        import torch
        from training.v3.head.oof import load_member, member_paths
        split_dir = Path(split_dir or fast_split_dir())
        split = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))
        self.owner = {v: m for m, (_, va) in enumerate(split["members"]) for v in va}
        self.members = [load_member(p, torch.device(device)) for p in member_paths(split_dir, len(split["members"]))]
        self.temperature = float(read_manifest(bundle_dir("fast"))["temperature"])
        self.device = torch.device(device)

    def check_contract(self, model_id: str, revision: str) -> None:
        for _, ck in self.members:
            c = ck["feature_contract"]["siglip"]
            if (c["model_id"], c["model_revision"]) != (model_id, revision):
                raise ValueError(f"window features {model_id}@{revision} != the members' {c}")

    def score(self, vid: str, emb) -> np.ndarray:
        """emb [W, k, D] -> p_anomalous [W]."""
        import torch
        from training.v3.head.train_head import predict
        if vid not in self.owner:
            raise ValueError(f"{vid} has no out-of-fold member (not a validation video)")
        model, ck = self.members[self.owner[vid]]
        probs = predict(model, torch.as_tensor(emb).float(), ck["config"], self.device)["probs"]
        return p_anomalous(probs, self.temperature)


def score_all(features_dir: Path, window_list: dict, scorer: Optional[OOFScorer] = None) -> Dict[str, dict]:
    scorer = scorer or OOFScorer()
    meta = window_list["metadata"]
    scorer.check_contract(meta["model_id"], meta["model_revision"])
    out = {}
    for v in window_list["videos"]:
        rec = _load(Path(features_dir) / f"{v['video_id']}.pt")
        p = scorer.score(v["video_id"], rec["emb"]) if rec["emb"].shape[0] else np.zeros(0)
        out[v["video_id"]] = {"class_name": v["class_name"], "starts": rec["starts"].numpy(), "p": np.asarray(p)}
    return out


# ---------------------------------------------------------------------------------------------------- fit
def stream_point(scores: Dict[str, dict], t: float) -> dict:
    """Stream-style numbers at threshold t (see the module docstring)."""
    anom = {v: s for v, s in scores.items() if s["class_name"] != NORMAL_CLASS and len(s["p"])}
    norm = {v: s for v, s in scores.items() if s["class_name"] == NORMAL_CLASS and len(s["p"])}
    caught = {v: bool((s["p"] >= t).any()) for v, s in anom.items()}
    by_class: Dict[str, list] = {}
    for v, s in anom.items():
        by_class.setdefault(s["class_name"], []).append(caught[v])
    nw = sum(len(s["p"]) for s in norm.values())
    nflag = sum(int((s["p"] >= t).sum()) for s in norm.values())
    hours = nw / TICKS_PER_HOUR
    incidents, pairs = 0, 0
    for s in norm.values():
        order = np.argsort(s["starts"])
        f, st = s["p"][order] >= t, s["starts"][order]
        last = -np.inf
        for flagged, start in zip(f, st):
            if flagged and start - last >= COOLDOWN_S:
                incidents += 1
                last = start
        pairs += int(np.sum(f[1:] & f[:-1]))
    aw = sum(len(s["p"]) for s in anom.values())
    rate = np.array([float((s["p"] >= t).mean()) for s in norm.values()])
    per_scene = ({"videos_0_flagged": int((rate == 0).sum()),
                  "videos_under_10pct_flagged": int((rate < 0.10).sum()),        # includes the 0 % ones
                  "videos_10_to_50pct_flagged": int(((rate >= 0.10) & (rate <= 0.50)).sum()),
                  "videos_over_50pct_flagged": int((rate > 0.50).sum()),
                  "mean_video_flag_rate": round(float(rate.mean()), 4),
                  "median_video_flag_rate": round(float(np.median(rate)), 4)} if len(rate) else {})
    return {
        "threshold": round(float(t), 6),
        "anomalous": {"videos": len(anom), "caught": int(sum(caught.values())),
                      "recall": round(float(np.mean(list(caught.values()))), 4),
                      "recall_by_class": {c: f"{sum(x)}/{len(x)}" for c, x in sorted(by_class.items())},
                      "windows": aw, "windows_flagged": int(sum(int((s["p"] >= t).sum()) for s in anom.values()))},
        "normal": {"videos": len(norm), "videos_with_a_flag": int(sum(bool((s["p"] >= t).any()) for s in norm.values())),
                   "windows": nw, "windows_flagged": nflag,
                   "false_alarms_per_tick": round(nflag / nw, 4) if nw else None,
                   "false_alarms_per_hour_at_15s": round(nflag / hours, 1) if nw else None,
                   "info_incidents_per_hour_with_60s_cooldown": round(incidents / hours, 1) if nw else None,
                   "info_two_flagged_ticks_in_a_row_per_hour": round(pairs / hours, 1) if nw else None,
                   "per_scene": per_scene},
    }


def p_distribution(p: np.ndarray) -> dict:
    if not len(p):
        return {"n": 0}
    q = np.percentile(p, [10, 50, 90, 99])
    return {"n": int(len(p)), "min": round(float(p.min()), 4), "p10": round(float(q[0]), 4),
            "median": round(float(q[1]), 4), "p90": round(float(q[2]), 4), "p99": round(float(q[3]), 4),
            "max": round(float(p.max()), 4)}


def fit(scores: Dict[str, dict], fast_threshold: Optional[float] = None) -> dict:
    from sklearn.metrics import roc_auc_score
    vids = [v for v, s in scores.items() if len(s["p"])]
    no_window = sorted(v for v, s in scores.items() if not len(s["p"]))
    vmax = np.array([float(scores[v]["p"].max()) for v in vids])
    pos = np.array([scores[v]["class_name"] != NORMAL_CLASS for v in vids])
    points = {f"{r:.2f}": stream_point(scores, threshold_for_recall(vmax, pos, r)) for r in TARGETS}
    res = {"method": "stream-style: anomalous video caught if >= 1 window has p >= t; t = highest threshold "
                     "catching >= target of anomalous validation videos; normal: flagged windows / windows",
           "scoring": "out-of-fold single member + fast temperature (7.3 method), p = 1 - p_cal(NormalVideos)",
           "data": "final-protocol validation videos only; 16-s windows at most 15 s apart; 8 fps 320x240 JPEG q85",
           "videos_with_windows": len(vids), "videos_without_a_window": no_window,
           "auc_video_max": round(float(roc_auc_score(pos, vmax)), 4),
           "normal_window_p": p_distribution(np.concatenate(
               [s["p"] for s in scores.values() if s["class_name"] == NORMAL_CLASS and len(s["p"])] or [np.zeros(0)])),
           "anomalous_video_max_p": p_distribution(vmax[pos]),
           "chosen_target": CHOSEN, "chosen_threshold": points[CHOSEN]["threshold"], "points": points,
           "ticks_per_hour": TICKS_PER_HOUR, "cooldown_s": COOLDOWN_S,
           "note": "the app averages 4 members, which softens probabilities slightly (as in 7.3)"}
    if fast_threshold is not None:
        res["at_fast_threshold"] = stream_point(scores, fast_threshold)
    return res


# ---------------------------------------------------------------------------------------------------- parity
def pick_windows(window_list: dict, features_dir: Path, n: int, seed: int = 0) -> list:
    """n windows (half from anomalous, half from normal videos), fixed by the seed."""
    rng = np.random.default_rng(seed)
    out = []
    for normal, count in ((False, n - n // 2), (True, n // 2)):
        vids = [v for v in window_list["videos"] if (v["class_name"] == NORMAL_CLASS) == normal
                and (Path(features_dir) / f"{v['video_id']}.pt").exists()]
        for i in rng.choice(len(vids), count, replace=False):
            v = vids[int(i)]
            rec = _load(Path(features_dir) / f"{v['video_id']}.pt")
            if rec["emb"].shape[0]:
                out.append((v, int(rng.integers(rec["emb"].shape[0]))))
    return out


def parity(n: int, out: Path, features_dir: Path = FEATURES, device: str = "cuda") -> dict:
    """Recompute n windows on this machine (same live code) and compare with the Kaggle features (as 7.2)."""
    import decord
    import torch
    import torch.nn.functional as F
    from inference.video_features import SiglipVisionEncoder
    wl = load_list()
    meta = wl["metadata"]
    man = {v["video_id"]: v for v in json.loads((V3_DIR / "data" / "manifest.json").read_text(encoding="utf-8"))["videos"]}
    picks = pick_windows(wl, features_dir, n)
    scorer = OOFScorer()
    enc = SiglipVisionEncoder(meta["model_id"], meta["model_revision"], device=device)
    rows = []
    for v, w in picks:
        rec = _load(Path(features_dir) / f"{v['video_id']}.pt")
        start = float(rec["starts"][w])
        t0 = time.time()
        vr = decord.VideoReader(str(V3_DIR / "data" / man[v["video_id"]]["rel_path"]))
        blobs, stamps = lw.window_jpegs(vr, lw.capture_times(start, float(v["duration_sec"])))
        emb, lay = lw.window_features(blobs, stamps, enc, meta["segment_index"])
        secs = time.time() - t0
        kag = rec["emb"][w].float()
        cos = F.cosine_similarity(emb, kag, dim=1).numpy()
        p_loc = float(scorer.score(v["video_id"], emb[None])[0])
        p_kag = float(scorer.score(v["video_id"], kag[None])[0])
        rows.append({"video_id": v["video_id"], "class": v["class_name"], "window_start_s": start,
                     "frames": len(blobs), "jpeg_bytes_local": sum(map(len, blobs)),
                     "jpeg_bytes_kaggle": int(rec["jpeg_bytes"][w]), "cos_min": float(cos.min()),
                     "cos_mean": float(cos.mean()), "p_local": p_loc, "p_kaggle": p_kag,
                     "abs_dp": abs(p_loc - p_kag), "seconds": round(secs, 2)})
        r = rows[-1]
        r["jpeg_bytes_diff"] = r["jpeg_bytes_local"] - r["jpeg_bytes_kaggle"]
        print(f"{r['video_id']:<44} start {start:7.1f}s | cos min {r['cos_min']:.5f} | p {p_loc:.4f} / {p_kag:.4f} "
              f"| |dp| {r['abs_dp']:.5f} | jpeg bytes {r['jpeg_bytes_local']} / {r['jpeg_bytes_kaggle']} "
              f"({r['jpeg_bytes_diff']:+d})", flush=True)
    res = {"n": len(rows), "device": device,
           "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "env_local": lw._env(), **parity_summary(rows), "windows": rows}
    Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def parity_summary(rows: Sequence[dict]) -> dict:
    """Feature, p and JPEG agreement over the parity windows. JPEG: Kaggle and the laptop run different OpenCV
    (libjpeg) builds (9.4b timing test: 4.14.0 vs 4.10.0), so encoded bytes may differ; only the total bytes per
    window are stored on Kaggle, so differences are reported on those totals."""
    rel = [abs(r["jpeg_bytes_local"] - r["jpeg_bytes_kaggle"]) / max(r["jpeg_bytes_kaggle"], 1) for r in rows]
    return {
        "cosine_min_over_all_segments": round(min(r["cos_min"] for r in rows), 6),
        "cosine_mean": round(float(np.mean([r["cos_mean"] for r in rows])), 6),
        "max_abs_dp": round(max(r["abs_dp"] for r in rows), 6),
        "median_abs_dp": round(float(np.median([r["abs_dp"] for r in rows])), 6),
        "jpeg": {"windows_identical_total_bytes": sum(r["jpeg_bytes_local"] == r["jpeg_bytes_kaggle"] for r in rows),
                 "windows_differing": sum(r["jpeg_bytes_local"] != r["jpeg_bytes_kaggle"] for r in rows),
                 "max_abs_byte_diff": max(abs(r["jpeg_bytes_local"] - r["jpeg_bytes_kaggle"]) for r in rows),
                 "max_rel_diff": round(max(rel), 6), "median_rel_diff": round(float(np.median(rel)), 6),
                 "note": "total JPEG bytes per window, laptop minus Kaggle (different OpenCV/libjpeg builds)"},
    }


# ---------------------------------------------------------------------------------------------------- apply
def apply(fit_path: Path, path: Optional[Path] = None) -> dict:
    """Write the fitted threshold into ``inference/live_threshold.json`` (run only after approval)."""
    from inference.live_config import LIVE_THRESHOLD_FILE
    res = json.loads(Path(fit_path).read_text(encoding="utf-8"))
    pt = res["points"][res["chosen_target"]]
    cfg = {"threshold": pt["threshold"], "fitted": True, "target_recall": float(res["chosen_target"]),
           "fitted_on": "16-s windows of the final protocol's validation videos (stream-style, out-of-fold)",
           "fit_file": Path(fit_path).name, "fitted_at": time.strftime("%Y-%m-%d"),
           "validation": {"recall": pt["anomalous"]["recall"],
                          "false_alarms_per_tick": pt["normal"]["false_alarms_per_tick"],
                          "false_alarms_per_hour_at_15s": pt["normal"]["false_alarms_per_hour_at_15s"]},
           "note": "Live (16-s window) flag threshold, step 9.4b (docs/v3_phase9_live_plan.md)."}
    Path(path or LIVE_THRESHOLD_FILE).write_text(json.dumps(cfg, indent=1) + "\n", encoding="utf-8")
    return cfg


def main(argv: Optional[Sequence[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--features", default=str(FEATURES))
    pa = sub.add_parser("parity")
    pa.add_argument("--n", type=int, default=20)
    pa.add_argument("--out", required=True)
    pa.add_argument("--features", default=str(FEATURES))
    pa.add_argument("--device", default="cuda")
    f = sub.add_parser("fit")
    f.add_argument("--out", required=True)
    f.add_argument("--features", default=str(FEATURES))
    ay = sub.add_parser("apply")
    ay.add_argument("--fit", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "verify":
        r = verify(Path(a.features))
        print(json.dumps({k: (v[:10] if isinstance(v, list) else v) for k, v in r.items()}, indent=1))
        print("VERIFY", "OK" if r["ok"] else "FAILED")
    elif a.cmd == "parity":
        r = parity(a.n, Path(a.out), Path(a.features), a.device)
        print(json.dumps({k: v for k, v in r.items() if k != "windows"}, indent=1))
    elif a.cmd == "fit":
        wl = load_list()
        fast_t = read_manifest(bundle_dir("fast")).get("binary_threshold")
        r = fit(score_all(Path(a.features), wl), fast_t)
        Path(a.out).write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(json.dumps(r, indent=1))
    else:
        print(json.dumps(apply(Path(a.fit)), indent=1))


if __name__ == "__main__":
    main()
