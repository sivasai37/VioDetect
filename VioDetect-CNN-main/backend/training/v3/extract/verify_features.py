"""
verify_features.py
==================
Checks an unpacked feature folder against the Kaggle video list and the official splits:

* every expected video has all three backbone files (and nothing unexpected is present),
* shapes / dtypes / finite values, model id + revision, extractor version,
* sampling metadata consistent across backbones (num_frames, fps, clip indices),
* coverage of every official split list (AR folds 1-4, Anomaly train/test).

    venv-v3\\Scripts\\python training\\v3\\extract\\verify_features.py
Writes ``features/_verify.json``.
"""

import json
import sys
from collections import Counter
from pathlib import Path

import torch

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from training.v3.common.env import V3_DIR  # noqa: E402
from training.v3.data.ucf_splits import AR_FOLDS, load_anomaly_split, load_ar_folds  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backbones import CLASS_NAMES, MODELS  # noqa: E402
from clip_sampling import NUM_SEGMENTS  # noqa: E402

SHAPES = {"videomae": {"emb": (NUM_SEGMENTS, 768), "k400_logits": (NUM_SEGMENTS, 400)},
          "siglip": {"emb": (NUM_SEGMENTS, 768)},
          "xclip": {"seg_logits": (NUM_SEGMENTS, len(CLASS_NAMES)), "video_logits": (len(CLASS_NAMES),)}}


def main() -> None:
    feat_dir = V3_DIR / "features"
    vl = json.loads((V3_DIR / "kaggle" / "video_list.json").read_text(encoding="utf-8"))["videos"]
    expected = {v["video_id"]: v for v in vl if v["collection"] != "event_normal_zip"}

    problems, ids_by_bb = [], {}
    frames, backends, collections = {}, Counter(), Counter()
    for bb, spec in SHAPES.items():
        d = feat_dir / MODELS[bb]["dir"]
        ids_by_bb[bb] = {p.stem for p in d.glob("*.pt")}
        for p in sorted(d.glob("*.pt")):
            x = torch.load(p, map_location="cpu", weights_only=True)
            vid = p.stem
            if x.get("model_id") != MODELS[bb]["id"] or x.get("model_revision") != MODELS[bb]["revision"]:
                problems.append(f"{bb}/{vid}: model {x.get('model_id')}@{x.get('model_revision')}")
            if x.get("extractor_version") != "v3.0":
                problems.append(f"{bb}/{vid}: extractor_version {x.get('extractor_version')}")
            for k, shape in spec.items():
                t = x.get(k)
                if t is None or tuple(t.shape) != shape:
                    problems.append(f"{bb}/{vid}: {k} shape {None if t is None else tuple(t.shape)} != {shape}")
                elif not torch.isfinite(t.float()).all():
                    problems.append(f"{bb}/{vid}: {k} has NaN/Inf")
                elif k == "emb" and float(t.float().std()) < 1e-4:
                    problems.append(f"{bb}/{vid}: {k} is constant")
            sig = (x["num_frames"], round(float(x["fps"]), 3), int(x["clip_idx"].sum()))
            if frames.setdefault(vid, sig) != sig:
                problems.append(f"{vid}: sampling metadata differs between backbones")
            if bb == "videomae":
                backends[x["decode_backend"]] += 1
                collections[x["collection"]] += 1
                if x["class_name"] not in CLASS_NAMES:
                    problems.append(f"{vid}: class {x['class_name']}")

    all_ids = set.union(*ids_by_bb.values())
    complete = set.intersection(*ids_by_bb.values())
    event = {v for v in complete if v.startswith("event_normal__")}
    missing_expected = sorted(set(expected) - complete)
    unexpected = sorted(complete - set(expected) - event)

    ar = load_ar_folds()
    an = load_anomaly_split()
    coverage = {}
    for fold in AR_FOLDS:
        for kind in ("train", "test"):
            ids = [v for v, f in ar.items() if f.get(fold) == kind]
            coverage[f"ar{fold}_{kind}"] = {"listed": len(ids), "missing": sorted(set(ids) - complete)}
    for kind in ("train", "test"):
        ids = [v for v, s in an.items() if s == kind]
        miss = sorted(set(ids) - complete)
        coverage[f"anomaly_{kind}"] = {"listed": len(ids), "missing_count": len(miss),
                                       "missing_non_train_normal": [m for m in miss
                                                                    if not m.startswith("train_normal__")]}

    nf = sorted(v[0] for v in frames.values())
    report = {
        "videos_complete": len(complete), "videos_incomplete": sorted(all_ids - complete),
        "per_backbone": {bb: len(v) for bb, v in ids_by_bb.items()},
        "collections": dict(collections), "event_normal": len(event),
        "missing_expected": missing_expected, "unexpected": unexpected,
        "decode_backend": dict(backends),
        "num_frames": {"min": nf[0], "median": nf[len(nf) // 2], "max": nf[-1],
                       "under_64_frames": sum(n < 64 for n in nf)},
        "split_coverage": {k: {kk: (len(vv) if isinstance(vv, list) and kk == "missing" else vv)
                               for kk, vv in c.items()} for k, c in coverage.items()},
        "split_missing_ids": {k: c["missing"] for k, c in coverage.items() if c.get("missing")},
        "problems": problems,
    }
    report["ok"] = not (problems or missing_expected or report["videos_incomplete"]
                        or any(c.get("missing") for c in coverage.values())
                        or coverage["anomaly_test"]["missing_count"]
                        or coverage["anomaly_train"]["missing_non_train_normal"])
    (feat_dir / "_verify.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "split_missing_ids"}, indent=1)[:4000])
    print("VERIFY OK" if report["ok"] else "VERIFY FOUND ISSUES")


if __name__ == "__main__":
    main()
