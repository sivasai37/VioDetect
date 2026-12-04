"""
v2_split.py
===========
V2's exact train / validation / test videos (``experiments/full14_expanded/
dataset_v2_manifest.json``: 569 / 42 / 43) as v3 video IDs, for the apples-to-apples
comparison with V2's 65.12 % (28/43) test accuracy.

Matching is by SHA-256 of V2's source file against the Hub hashes, preferring the ID
whose file name matches when the Hub holds the same file twice (e.g. Assault050 ==
Robbery138). Frozen to ``data/splits/v2_split.json``; V2's per-video test predictions
(``final_test_predictions.csv``) are stored alongside as the V2 baseline.

    venv-v3\\Scripts\\python -m training.v3.data.v2_split
"""

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import BACKEND_DIR, DATA_DIR, SPLITS_DIR, V3_DIR  # noqa: E402
from training.v3.data.ucf_splits import load_anomaly_split  # noqa: E402

V2_DIR = BACKEND_DIR / "training" / "experiments" / "full14_expanded"
V2_MANIFEST = V2_DIR / "dataset_v2_manifest.json"
V2_PREDICTIONS = V2_DIR / "final_test_evaluation" / "final_test_predictions.csv"
V2_SPLIT_FILE = SPLITS_DIR / "v2_split.json"
SPLIT_NAMES = {"train": "train", "validation": "val", "test": "test"}


def build() -> dict:
    hashes = json.loads((DATA_DIR / "download_state.json").read_text(encoding="utf-8"))["hashes"]
    vl = json.loads((V3_DIR / "kaggle" / "video_list.json").read_text(encoding="utf-8"))["videos"]
    by_sha = defaultdict(list)
    for v in vl:
        if v.get("sha256"):
            by_sha[v["sha256"]].append(v)

    out = {"train": [], "val": [], "test": []}
    for name, rec in sorted(json.loads(V2_MANIFEST.read_text(encoding="utf-8"))["videos"].items()):
        src = rec["source_path"]
        sha = (hashes.get(src) or {}).get("sha256") or hashlib.sha256(Path(src).read_bytes()).hexdigest()
        cands = by_sha.get(sha)
        if not cands:
            raise RuntimeError(f"V2 video {name} has no Hub match")
        exact = [c for c in cands if Path(c["hub_path"]).name == name]
        out[SPLIT_NAMES[rec["assigned_split"]]].append((exact or cands)[0]["video_id"])

    v2_pred = {}
    with open(V2_PREDICTIONS, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v2_pred[row["video_stem"]] = row
    stem_to_id = {Path(v).name.split("__")[-1]: v for v in out["test"]}
    predictions = {stem_to_id[s]: {"true": r["true_class"], "pred": r["pred_class"],
                                   "normal_score": float(r["normal_score"])} for s, r in v2_pred.items()}
    if set(predictions) != set(out["test"]):
        raise RuntimeError("V2 predictions do not cover exactly the V2 test set")

    an = load_anomaly_split()
    out = {k: sorted(v) for k, v in out.items()}
    return {**out,
            "test_not_in_anomaly_test": sorted(v for v in out["test"] if an.get(v) != "test"),
            "v2_test_predictions": predictions,
            "source": str(V2_MANIFEST.relative_to(BACKEND_DIR))}


def load() -> dict:
    if not V2_SPLIT_FILE.exists():
        V2_SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        V2_SPLIT_FILE.write_text(json.dumps(build(), indent=1), encoding="utf-8")
    return json.loads(V2_SPLIT_FILE.read_text(encoding="utf-8"))


if __name__ == "__main__":
    s = load()
    print({k: len(v) for k, v in s.items() if isinstance(v, (list, dict))})
