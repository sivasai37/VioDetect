"""
report.py
=========
Compare finished runs from their ``<fold>/predictions.csv`` files (test videos, scored once):
accuracy, macro-F1, top-3, group accuracy, per-class F1 and pooled group recall, plus
validation macro-F1 (the only number used for selection) from ``summary.json``.

Groups (as in docs/v3_phase3_results.md): Theft = Stealing/Shoplifting/Burglary/Robbery,
Violence = Fighting/Assault/Abuse, Fire = Arson/Explosion; every other class is its own group.

For single-split protocols (``anomaly``/``final``: Anomaly_Test) per-class F1 is shown with
its support, and binary / frame-level AUC come from ``test_metrics.json``.

Usage (from backend/, venv-v3)::

    venv-v3\\Scripts\\python -m training.v3.head.report b4_mil_siglip t2_textmil_siglip --out report.md
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

import numpy as np  # noqa: E402
from sklearn.metrics import f1_score, roc_auc_score  # noqa: E402

from utils.constants import CLASS_NAMES  # noqa: E402

V3_DIR = Path(__file__).resolve().parents[1]
NORMAL_INDEX = CLASS_NAMES.index("NormalVideos")
GROUPS = {"Theft": ["Stealing", "Shoplifting", "Burglary", "Robbery"], "Violence": ["Fighting", "Assault", "Abuse"],
          "Fire": ["Arson", "Explosion"]}
GROUP_OF = {c: g for g, cs in GROUPS.items() for c in cs}
GROUP_NAMES = list(GROUPS) + [c for c in CLASS_NAMES if c not in GROUP_OF]


def group(c: str) -> str:
    return GROUP_OF.get(c, c)


def read_predictions(path: Path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    y = np.array([CLASS_NAMES.index(r["true"]) for r in rows])
    p = np.array([[float(r[f"p_{c}"]) for c in CLASS_NAMES] for r in rows])
    return y, p


def fold_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    pred = p.argmax(1)
    top3 = np.argsort(-p, 1)[:, :3]
    present = sorted(set(y.tolist()))
    f1 = f1_score(y, pred, labels=list(range(len(CLASS_NAMES))), average=None, zero_division=0)
    yb = (y != NORMAL_INDEX).astype(int)
    binary_auc = float(roc_auc_score(yb, 1 - p[:, NORMAL_INDEX])) if len(set(yb.tolist())) == 2 else None
    gt = np.array([group(CLASS_NAMES[i]) for i in y])
    gp = np.array([group(CLASS_NAMES[i]) for i in pred])
    return {"n": len(y), "accuracy": float((pred == y).mean()), "top3": float((top3 == y[:, None]).any(1).mean()),
            "macro_f1": float(f1_score(y, pred, labels=present, average="macro", zero_division=0)),
            "group_accuracy": float((gt == gp).mean()), "binary_auc": binary_auc,
            "per_class_f1": {c: float(f1[i]) for i, c in enumerate(CLASS_NAMES)},
            "support": {c: int((y == i).sum()) for i, c in enumerate(CLASS_NAMES)},
            "group_true": gt.tolist(), "group_pred": gp.tolist()}


def ms(v: List[float]) -> str:
    v = [x for x in v if x is not None]
    if not v:
        return "–"
    return f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def load_run(name: str, runs_dir: Path, subdir_glob: str = "*", segments: int = None) -> dict:
    """``segments``: read the k-segment evaluation (predictions_<k>seg.csv, system model@<k>seg)."""
    d = runs_dir / name
    folds = {}
    fname = f"predictions_{segments}seg.csv" if segments else "predictions.csv"
    system = f"model@{segments}seg" if segments else "model"
    for pf in sorted(d.glob(f"{subdir_glob}/{fname}")):
        y, p = read_predictions(pf)
        m = fold_metrics(y, p)
        tm = pf.parent / "test_metrics.json"
        t = json.loads(tm.read_text(encoding="utf-8"))["test"].get(system) if tm.exists() else None
        if t:                                    # frame-level AUC exists only for Anomaly_Test runs
            fl = t.get("frame_level") or {}
            key = "mil_anomaly_score" if "mil_anomaly_score" in fl else "segment_p_violent"
            m["frame_auc"] = (fl.get(key) or {}).get("frame_auc")
        folds[pf.parent.name] = m
    if not folds:
        raise FileNotFoundError(f"No {fname} under {d}")
    val = None
    sj = d / "summary.json"
    if sj.exists():
        s = json.loads(sj.read_text(encoding="utf-8"))
        val = (s.get("val") or {}).get("macro_f1")
    return {"name": name + (f" @{segments}seg" if segments else ""), "folds": folds, "val_macro_f1": val}


def render(runs: List[dict]) -> str:
    multi = all(len(r["folds"]) > 1 for r in runs)
    lines = ["## Summary" + (" (mean ± std over folds)" if multi else ""), "",
             "| run | val macro-F1 (selection) | test acc | test macro-F1 | top-3 | group acc | binary AUC | frame AUC |",
             "|---|---|---|---|---|---|---|---|"]
    for r in runs:
        f = list(r["folds"].values())
        v = r["val_macro_f1"]
        vs = "–" if v is None else (f"{v['mean']:.3f} ± {v['std']:.3f}" if v.get("n", 1) > 1 else f"{v['mean']:.3f}")
        lines.append(f"| {r['name']} | {vs} | {ms([m['accuracy'] for m in f])} | {ms([m['macro_f1'] for m in f])} | "
                     f"{ms([m['top3'] for m in f])} | {ms([m['group_accuracy'] for m in f])} | "
                     f"{ms([m.get('binary_auc') for m in f])} | {ms([m.get('frame_auc') for m in f])} |")

    sup = list(runs[0]["folds"].values())[0]["support"]
    head = "| class |" + (" support |" if not multi else "") + " " + " | ".join(r["name"] for r in runs) + " |"
    lines += ["", "## Per-class test F1", "", head, "|---" * (len(runs) + 1 + (0 if multi else 1)) + "|"]
    for c in CLASS_NAMES:
        cells = [ms([m["per_class_f1"][c] for m in r["folds"].values()]) for r in runs]
        lines.append(f"| {c} |" + ("" if multi else f" {sup[c]} |") + " " + " | ".join(cells) + " |")

    lines += ["", "## Group recall (pooled over folds) and the main confusion", "",
              "| group | n | " + " | ".join(r["name"] for r in runs) + " |", "|---" * (len(runs) + 2) + "|"]
    for g in GROUP_NAMES:
        cells, n = [], 0
        for r in runs:
            gt = np.concatenate([m["group_true"] for m in r["folds"].values()])
            gp = np.concatenate([m["group_pred"] for m in r["folds"].values()])
            sel = gt == g
            n = int(sel.sum())
            if not n:
                cells.append("–")
                continue
            wrong = gp[sel][gp[sel] != g]
            conf = ""
            if len(wrong):
                vals, cnt = np.unique(wrong, return_counts=True)
                conf = f" (→ {vals[cnt.argmax()]} {cnt.max()})"
            cells.append(f"{(gp[sel] == g).mean():.2f}{conf}")
        lines.append(f"| {g} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--runs-dir", default=str(V3_DIR / "runs"))
    ap.add_argument("--subdir", default="*", help="glob for fold folders, e.g. 'fold*' or 'anomaly' or 'final'")
    ap.add_argument("--segments", default=None,
                    help="comma list, e.g. '32,16,8': also report the k-segment evaluations (32 = full)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ks = [int(k) for k in a.segments.split(",")] if a.segments else [32]
    text = render([load_run(n, Path(a.runs_dir), a.subdir, None if k == 32 else k) for n in a.runs for k in ks])
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return text


if __name__ == "__main__":
    main()
