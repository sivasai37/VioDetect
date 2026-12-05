"""
eval_segments.py
================
Re-score a finished run's test sets with fewer segments per video (Phase 4.2 speed vs accuracy),
using the saved member checkpoints -- no retraining, no test-time selection.

For each fold folder: load ``member*/best.pt`` (or ``best.pt``), take the cached 32 segments
at the positions nearest to k equal segment centres (``train_head.subsample_index``), average
the members' probabilities and write ``predictions_<k>seg.csv`` next to ``predictions.csv``
plus ``segments_eval.json`` (accuracy, macro-F1, binary AUC per k). ``report.py --segments``
then reads them like the full-length results.

Usage (from backend/, venv-v3)::

    venv-v3\\Scripts\\python -m training.v3.head.eval_segments b4_mil_siglip s1_mil_vs_h128 --segments 16,8
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.head import train_head as th  # noqa: E402  (sets up env)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402
from training.v3.head.features import NORMAL_INDEX, load_feature_bank  # noqa: E402
from training.v3.head.metrics import classification_metrics  # noqa: E402
from training.v3.head.model import build_model  # noqa: E402


def load_members(fold_dir: Path, device):
    paths = sorted(fold_dir.glob("member*/best.pt")) or [fold_dir / "best.pt"]
    models = []
    for p in paths:
        ck = torch.load(p, map_location="cpu", weights_only=True)
        layout = [(b, ck["dims"][b]) for b in ck["backbones"]]
        m = build_model(ck["config"]["model"], ck["in_dim"], len(CLASS_NAMES), ck["normal_index"], layout=layout)
        m.load_state_dict(ck["state_dict"])
        models.append((m.to(device).eval(), ck))
    return models


def run(name: str, ks, runs_dir: Path, features_dir: Path, device) -> dict:
    exp = runs_dir / name
    cfg = th.yaml.safe_load((exp / "config.yaml").read_text(encoding="utf-8"))
    bank = load_feature_bank(features_dir, cfg["backbones"], with_xclip=False, log=lambda *_: None)
    out = {}
    for fold_dir in sorted(p for p in exp.iterdir() if (p / "split.json").exists()):
        split = json.loads((fold_dir / "split.json").read_text(encoding="utf-8"))
        test_ids = split["test"]
        x = bank.x[bank.indices(test_ids)]
        y = bank.labels[bank.indices(test_ids)].numpy()
        members = load_members(fold_dir, device)
        if members[0][1]["feature_contract"] != bank.models:
            raise ValueError(f"{fold_dir}: features differ from the ones the model was trained on")
        res = {}
        for k in ks:
            xs = x[:, th.subsample_index(x.shape[1], k)]
            preds = [th.predict(m, xs, ck["config"], device) for m, ck in members]
            pred = {n: np.mean([p[n] for p in preds], axis=0) for n in preds[0]}
            m = classification_metrics(y, pred["probs"], CLASS_NAMES, NORMAL_INDEX)
            res[k] = {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "binary_auc": m["binary"]["roc_auc"]}
            th.write_predictions(fold_dir / f"predictions_{k}seg.csv", test_ids, y, pred, None)
        (fold_dir / "segments_eval.json").write_text(json.dumps(
            {"note": "test re-scored with k of the cached 32 segments (nearest to k equal segment centres); "
                     "same weights, no retraining", "results": res}, indent=1), encoding="utf-8")
        out[fold_dir.name] = res
        print(f"{name}/{fold_dir.name}: " + " | ".join(
            f"{k} seg acc {r['accuracy']:.3f} F1 {r['macro_f1']:.3f}" for k, r in res.items()))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--segments", default="16,8")
    ap.add_argument("--runs-dir", default=str(V3_DIR / "runs"))
    ap.add_argument("--features-dir", default=str(V3_DIR / "features"))
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    ks = [int(k) for k in a.segments.split(",")]
    for name in a.runs:
        run(name, ks, Path(a.runs_dir), Path(a.features_dir), torch.device(a.device))


if __name__ == "__main__":
    main()
