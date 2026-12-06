"""
fit_binary.py  (Phase 7.3)
==========================
Violent / non-violent threshold per app mode, fitted on **validation only**.

* Validation = the final protocol's out-of-fold predictions (1,102 non-Anomaly_Test videos; each scored by the
  one ensemble member that did not train on it), at the mode's segment count, with the bundle's temperature.
  This is the same validation the temperature and the class/group thresholds were fitted on (Phase 5 e).
* Score = p_anomalous = 1 - calibrated p(NormalVideos), exactly what the app computes.
* Operating point "recall r": the highest threshold whose validation recall of anomalous videos is >= r.
  Reported with the validation false-alarm rate (share of Normal videos flagged) and precision.

Step 1 (validation only)::

    venv-v3\\Scripts\\python -m inference.fit_binary

writes ``<run>/final/binary_<k>seg.json``. Step 2, after the operating point is chosen (``MODES[mode]
["binary_target"]`` in bundles.py), scores Anomaly_Test **once** for that point::

    venv-v3\\Scripts\\python -m inference.fit_binary --test
"""

import argparse
import csv
import json
import sys
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from inference.bundles import MODES, bundle_dir, read_manifest  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402
from training.v3.head.calibrate import apply_temperature  # noqa: E402
from utils.constants import CLASS_NAMES  # noqa: E402

NORMAL = CLASS_NAMES.index("NormalVideos")
TARGETS = (0.90, 0.95, 0.98)


def threshold_for_recall(score: np.ndarray, pos: np.ndarray, target: float) -> float:
    """Highest t with recall(score >= t) >= target."""
    s = np.sort(score[pos])[::-1]
    k = int(np.ceil(target * len(s))) - 1           # need at least k+1 positives above t
    return float(s[k])


def point(score: np.ndarray, pos: np.ndarray, t: float, y=None) -> dict:
    flag = score >= t
    out = {"threshold": t, "n_anomalous": int(pos.sum()), "n_normal": int((~pos).sum()),
           "recall": float(flag[pos].mean()), "false_alarm_rate": float(flag[~pos].mean()),
           "precision": float(pos[flag].mean()) if flag.any() else None,
           "flagged": int(flag.sum())}
    if y is not None:
        out["recall_by_class"] = {c: f"{int(flag[y == i].sum())}/{int((y == i).sum())}"
                                  for i, c in enumerate(CLASS_NAMES) if i != NORMAL and (y == i).any()}
    return out


def p_anomalous(probs: np.ndarray, temperature: float) -> np.ndarray:
    return 1.0 - apply_temperature(np.asarray(probs, dtype=np.float64), temperature)[:, NORMAL]


def fit(mode: str) -> dict:
    from training.v3.head.oof import oof_predictions
    import torch
    spec = MODES[mode]
    man = read_manifest(bundle_dir(mode))
    split_dir = V3_DIR / "runs" / spec["run"] / spec["split"]
    oof = oof_predictions(split_dir, V3_DIR / "features", torch.device("cpu"), segments=man["segments"])
    ids = sorted(oof)
    y = np.array([oof[v]["y"] for v in ids])
    score = p_anomalous(np.stack([oof[v]["probs"] for v in ids]), man["temperature"])
    pos = y != NORMAL
    res = {"mode": mode, "run": spec["run"], "segments": man["segments"], "temperature": man["temperature"],
           "score": "p_anomalous = 1 - p_cal(NormalVideos)",
           "val": {"n": len(ids), "auc": float(roc_auc_score(pos, score)),
                   "points": {f"{t:.2f}": point(score, pos, threshold_for_recall(score, pos, t), y)
                              for t in TARGETS}},
           "note": "validation = out-of-fold single-member probabilities (final protocol); "
                   "the app averages 4 members, which softens probabilities slightly"}
    path = split_dir / f"binary_{man['segments']}seg.json"
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def score_test(mode: str) -> dict:
    spec = MODES[mode]
    target = spec.get("binary_target")
    if target is None:
        raise ValueError(f"{mode}: choose MODES['{mode}']['binary_target'] on validation before scoring the test set")
    man = read_manifest(bundle_dir(mode))
    split_dir = V3_DIR / "runs" / spec["run"] / spec["split"]
    path = split_dir / f"binary_{man['segments']}seg.json"
    res = json.loads(path.read_text(encoding="utf-8"))
    if "test" in res:
        raise ValueError(f"{path} already holds a test score; Anomaly_Test is scored once")
    with open(split_dir / spec["reference_predictions"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([CLASS_NAMES.index(r["true"]) for r in rows])
    probs = np.array([[float(r[f"p_{c}"]) for c in CLASS_NAMES] for r in rows])
    score = p_anomalous(probs, man["temperature"])
    pos = y != NORMAL
    t = res["val"]["points"][target]["threshold"]
    res["chosen"] = target
    res["test"] = {"n": len(rows), "set": "Anomaly_Test", "auc": float(roc_auc_score(pos, score)),
                   "point": point(score, pos, t, y)}
    path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(MODES), action="append")
    ap.add_argument("--test", action="store_true", help="score Anomaly_Test once at the chosen operating point")
    a = ap.parse_args(argv)
    for mode in a.mode or list(MODES):
        r = score_test(mode) if a.test else fit(mode)
        print(json.dumps({k: v for k, v in r.items() if k != "note"}, indent=1))


if __name__ == "__main__":
    main()
