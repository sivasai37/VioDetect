"""
verify_person.py
================
Checks the Phase 5 (b) person-crop features (``siglip2_base_224_person``) before they are used:

* the two Kaggle shards do not overlap and together cover exactly the ``siglip2_base_224`` videos,
* model / detector id + revision, crop settings, extractor version, no errors in the extraction logs,
* shapes, dtypes, finite values, boxes inside [0, 1], n_persons in a sane range,
* frame sampling identical to ``siglip2_base_224`` (num_frames, fps, stride, segment_bounds, clip_idx),
* segments where no frame had a person (whole frames encoded) agree with ``siglip2_base_224`` (cosine),
* per-class / per-collection share of frames with a person.

    venv-v3\\Scripts\\python training\\v3\\extract\\verify_person.py --src <dir with s0/ s1/ unpacked tars>
Writes ``features/_verify_person.json``.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))
from training.v3.common.env import V3_DIR  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import MODELS  # noqa: E402
from clip_sampling import NUM_SEGMENTS, SIGLIP_FRAMES_PER_CLIP  # noqa: E402

SAMPLING_KEYS = ("num_frames", "fps", "stride", "segment_bounds", "clip_idx", "class_name", "collection")


def same(a, b) -> bool:
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.shape == b.shape and bool(torch.equal(a, b))
    return a == b


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="folder holding s0/ and s1/ (each an unpacked shard tar)")
    args = ap.parse_args()
    src = Path(args.src)
    cfg = MODELS["siglip_person"]
    base_dir = V3_DIR / "features" / MODELS["siglip"]["dir"]
    F_ = SIGLIP_FRAMES_PER_CLIP

    shards = {s: {p.stem: p for p in (src / s / "features" / cfg["dir"]).glob("*.pt")} for s in ("s0", "s1")}
    base_ids = {p.stem for p in base_dir.glob("*.pt")}
    overlap = sorted(set(shards["s0"]) & set(shards["s1"]))
    files = {**shards["s0"], **shards["s1"]}

    log_rows, log_errors = 0, []
    for lf in src.glob("s*/features/_logs/*/extraction_log.jsonl"):
        for line in lf.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            log_rows += 1
            if r.get("status") != "ok":
                log_errors.append(r.get("video_id"))

    problems = []
    frames_pp = defaultdict(lambda: [0, 0])          # class -> [frames with person, frames]
    coll_pp = defaultdict(lambda: [0, 0])
    vid_pp, vid_class = {}, {}
    cos_noperson, cos_person = [], []
    for vid in sorted(files):
        x = torch.load(files[vid], map_location="cpu", weights_only=True)
        if x.get("model_id") != cfg["id"] or x.get("model_revision") != cfg["revision"]:
            problems.append(f"{vid}: model {x.get('model_id')}@{x.get('model_revision')}")
        det = cfg["detector"]
        if x.get("detector_id") != det["id"] or x.get("detector_revision") != det["revision"]:
            problems.append(f"{vid}: detector {x.get('detector_id')}@{x.get('detector_revision')}")
        for k in ("person_threshold", "margin", "min_side"):
            if x.get(k) != cfg[k]:
                problems.append(f"{vid}: {k}={x.get(k)} != {cfg[k]}")
        if x.get("extractor_version") != "v3.0":
            problems.append(f"{vid}: extractor_version {x.get('extractor_version')}")
        shapes = {"emb": (NUM_SEGMENTS, 768), "person_boxes": (NUM_SEGMENTS, F_, 4), "n_persons": (NUM_SEGMENTS, F_)}
        bad = False
        for k, shp in shapes.items():
            t = x.get(k)
            if t is None or tuple(t.shape) != shp:
                problems.append(f"{vid}: {k} shape {None if t is None else tuple(t.shape)} != {shp}")
                bad = True
            elif not torch.isfinite(t.float()).all():
                problems.append(f"{vid}: {k} has NaN/Inf")
                bad = True
        if bad:
            continue
        if float(x["emb"].float().std()) < 1e-4:
            problems.append(f"{vid}: emb is constant")
        b = x["person_boxes"].float()
        if (b < -1e-3).any() or (b > 1 + 1e-3).any() or ((b[..., 2:] - b[..., :2]) <= 0).any():
            problems.append(f"{vid}: person_boxes outside [0,1] or empty")
        n = x["n_persons"]
        if (n < 0).any() or (n > 300).any():
            problems.append(f"{vid}: n_persons out of range")

        if vid not in base_ids:
            continue
        y = torch.load(base_dir / f"{vid}.pt", map_location="cpu", weights_only=True)
        for k in SAMPLING_KEYS:
            if not same(x.get(k), y.get(k)):
                problems.append(f"{vid}: sampling '{k}' differs from {MODELS['siglip']['dir']}")
        cos = F.cosine_similarity(x["emb"].float(), y["emb"].float(), dim=1)
        none = (n == 0).all(1)
        cos_noperson += cos[none].tolist()
        cos_person += cos[~none].tolist()

        has = int((n > 0).sum())
        frames_pp[x["class_name"]][0] += has
        frames_pp[x["class_name"]][1] += n.numel()
        coll_pp[x["collection"]][0] += has
        coll_pp[x["collection"]][1] += n.numel()
        vid_pp[vid] = has / n.numel()
        vid_class[vid] = x["class_name"]

    def q(v):
        if not v:
            return None
        t = torch.tensor(v)
        return {"n": len(v), "min": round(float(t.min()), 4), "p01": round(float(t.quantile(0.01)), 4),
                "median": round(float(t.median()), 4), "mean": round(float(t.mean()), 4)}

    by_class = {}
    for c, (h, tot) in sorted(frames_pp.items()):
        ps = torch.tensor([p for v, p in vid_pp.items() if vid_class[v] == c])
        by_class[c] = {"frames_with_person": round(h / tot, 3), "videos": len(ps),
                       "video_median": round(float(ps.median()), 3),
                       "videos_under_25pct": int((ps < 0.25).sum())}
    out = {
        "shard_counts": {s: len(v) for s, v in shards.items()},
        "shard_overlap": overlap,
        "videos": len(files),
        "base_videos": len(base_ids),
        "missing_vs_base": sorted(base_ids - set(files)),
        "extra_vs_base": sorted(set(files) - base_ids),
        "log_rows": log_rows,
        "log_errors": log_errors,
        "problems": problems[:200],
        "n_problems": len(problems),
        "cosine_vs_base_segments_without_person": q(cos_noperson),
        "cosine_vs_base_segments_with_person": q(cos_person),
        "frames_with_person_by_class": by_class,
        "frames_with_person_by_collection": {c: round(h / t, 3) for c, (h, t) in sorted(coll_pp.items())},
        "videos_with_no_person_at_all": sum(1 for p in vid_pp.values() if p == 0),
    }
    path = V3_DIR / "features" / "_verify_person.json"
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
