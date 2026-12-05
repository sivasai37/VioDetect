"""
calibrate.py
============
Phase 5 (e): app output = top-3 + calibrated confidence + an "uncertain" answer with a group fallback.

Everything is **fitted on out-of-fold validation predictions only** (oof.py) and then applied, unchanged,
to the split's test videos (``predictions.csv``, scored once):

1. Temperature scaling: one scalar T minimising validation NLL of ``softmax(log p / T)``.
2. Three-tier decision per video, with calibrated class probabilities p and group probabilities
   P(g) = sum of p over the group's classes (groups.py):

   * **class**     if max p >= tau_class                    -> "Fighting (82%)"
   * **group**     elif max P(g) >= tau_group               -> "Violence (Fighting / Assault?)"
   * **uncertain** otherwise                                -> "Uncertain -- top-3: ..."

   tau_class / tau_group are the smallest thresholds whose validation precision reaches the targets
   (``--targets``, default 0.6/0.7/0.8 -- one operating point each; the same target for both tiers):
   class precision among class answers, group precision among group answers.

Reported per split: ECE and NLL before/after scaling, coverage and precision of each tier, the
"confidently wrong" rate (a class or group answer that is wrong), top-3 for uncertain videos, and
what happens to each weak class. Writes ``calibration.json`` next to ``predictions.csv``.

Usage (from backend/, venv-v3)::

    venv-v3\\Scripts\\python -m training.v3.head.calibrate q2_mil_so400m t2_textmil_siglip --subdir "fold*"
    venv-v3\\Scripts\\python -m training.v3.head.calibrate app_q2_mil_so400m --subdir final
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402
from training.v3.head.groups import CLASS_TO_GROUP, GROUP_NAMES  # noqa: E402

WEAK = ["Shooting", "Assault", "Fighting", "Abuse"]
G = np.zeros((len(CLASS_NAMES), len(GROUP_NAMES)), dtype=np.float64)
G[np.arange(len(CLASS_NAMES)), CLASS_TO_GROUP] = 1.0
CTG = np.array(CLASS_TO_GROUP)


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(y: np.ndarray, p: np.ndarray) -> float:
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1)).mean())


def fit_temperature(y: np.ndarray, p: np.ndarray) -> float:
    """Grid + golden-section-free refinement on log T in [-2, 2] (T in ~[0.14, 7.4]); 1-D, so a fine grid is exact enough."""
    grid = np.exp(np.linspace(-2, 2, 401))
    losses = [nll(y, apply_temperature(p, t)) for t in grid]
    return float(grid[int(np.argmin(losses))])


def ece(y: np.ndarray, p: np.ndarray, bins: int = 15) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (conf > lo) & (conf <= hi)
        if sel.any():
            total += sel.mean() * abs((pred[sel] == y[sel]).mean() - conf[sel].mean())
    return float(total)


# ---------------------------------------------------------------------------
# Three-tier decision
# ---------------------------------------------------------------------------

def _min_threshold(conf: np.ndarray, correct: np.ndarray, target: float) -> float:
    """Smallest threshold t such that precision of {conf >= t} reaches ``target`` (1.01 = never answer)."""
    order = np.argsort(-conf)
    c, ok = conf[order], correct[order].astype(float)
    prec = np.cumsum(ok) / np.arange(1, len(ok) + 1)
    good = np.where(prec >= target)[0]
    if not len(good):
        return 1.01
    k = good.max()                                   # largest accepted set that still meets the target
    return float(c[k])


def fit_thresholds(y: np.ndarray, p: np.ndarray, class_target: float, group_target: float) -> Dict[str, float]:
    t_class = _min_threshold(p.max(1), p.argmax(1) == y, class_target)
    rest = p.max(1) < t_class
    pg = p @ G
    if rest.any():
        t_group = _min_threshold(pg[rest].max(1), pg[rest].argmax(1) == CTG[y[rest]], group_target)
    else:
        t_group = 1.01
    return {"tau_class": t_class, "tau_group": max(t_group, 0.0)}


def decide(p: np.ndarray, th: Dict[str, float]) -> List[dict]:
    pg = p @ G
    out = []
    for i in range(len(p)):
        top3 = np.argsort(-p[i])[:3]
        if p[i].max() >= th["tau_class"]:
            out.append({"tier": "class", "answer": CLASS_NAMES[int(top3[0])], "confidence": float(p[i].max())})
        elif pg[i].max() >= th["tau_group"]:
            g = int(pg[i].argmax())
            members = [CLASS_NAMES[int(c)] for c in top3 if CTG[c] == g]
            out.append({"tier": "group", "answer": GROUP_NAMES[g], "confidence": float(pg[i].max()),
                        "likely": members})
        else:
            out.append({"tier": "uncertain", "answer": None, "confidence": float(p[i].max())})
        out[-1]["top3"] = [(CLASS_NAMES[int(c)], float(p[i, c])) for c in top3]
    return out


def evaluate(y: np.ndarray, p: np.ndarray, th: Dict[str, float]) -> dict:
    d = decide(p, th)
    tier = np.array([x["tier"] for x in d])
    pred, pg = p.argmax(1), (p @ G).argmax(1)
    top3 = np.argsort(-p, 1)[:, :3]
    cls_ok = pred == y
    grp_ok = pg == CTG[y]
    t3_ok = (top3 == y[:, None]).any(1)
    n = len(y)

    def frac(sel):
        return float(sel.mean()) if n else None

    def prec(sel, ok):
        return float(ok[sel].mean()) if sel.any() else None

    c, g, u = tier == "class", tier == "group", tier == "uncertain"
    res = {"n": n, "coverage": {"class": frac(c), "group": frac(g), "uncertain": frac(u)},
           "precision": {"class": prec(c, cls_ok), "group": prec(g, grp_ok)},
           "uncertain_top3": prec(u, t3_ok),
           "confidently_wrong": float(((c & ~cls_ok) | (g & ~grp_ok)).mean()),
           "plain_accuracy": float(cls_ok.mean()), "plain_group_accuracy": float(grp_ok.mean()),
           "top3": float(t3_ok.mean())}
    weak = {}
    for name in WEAK:
        sel = y == CLASS_NAMES.index(name)
        if not sel.any():
            continue
        weak[name] = {"n": int(sel.sum()), "class_correct": int((c & cls_ok & sel).sum()),
                      "group_correct": int((g & grp_ok & sel).sum()), "uncertain": int((u & sel).sum()),
                      "uncertain_top3_hit": int((u & t3_ok & sel).sum()),
                      "confidently_wrong": int((((c & ~cls_ok) | (g & ~grp_ok)) & sel).sum())}
    res["weak_classes"] = weak
    return res


# ---------------------------------------------------------------------------
# Runs
# ---------------------------------------------------------------------------

def read_test(pred_csv: Path):
    from training.v3.head.report import read_predictions
    return read_predictions(pred_csv)


def calibrate_split(split_dir: Path, features_dir: Path, device, targets, bank=None, segments: int = None) -> dict:
    """``targets``: precision targets (same for class and group answers); one operating point per target."""
    from training.v3.head.oof import oof_predictions
    oof = oof_predictions(split_dir, features_dir, device, bank=bank)
    ids = sorted(oof)
    yv = np.array([oof[v]["y"] for v in ids])
    pv = np.stack([oof[v]["probs"] for v in ids]).astype(np.float64)
    T = fit_temperature(yv, pv)
    pv_c = apply_temperature(pv, T)

    fname = f"predictions_{segments}seg.csv" if segments else "predictions.csv"
    yt, pt = read_test(split_dir / fname)
    pt_c = apply_temperature(pt.astype(np.float64), T)
    points = {}
    for tgt in targets:
        th = fit_thresholds(yv, pv_c, tgt, tgt)
        points[f"{tgt:.2f}"] = {"thresholds": th, "val": evaluate(yv, pv_c, th), "test": evaluate(yt, pt_c, th)}
    return {"temperature": T, "segments": segments or 32,
            "val": {"n": len(yv), "nll_raw": nll(yv, pv), "nll_cal": nll(yv, pv_c), "ece_raw": ece(yv, pv),
                    "ece_cal": ece(yv, pv_c)},
            "test": {"n": len(yt), "nll_raw": nll(yt, pt), "nll_cal": nll(yt, pt_c), "ece_raw": ece(yt, pt),
                     "ece_cal": ece(yt, pt_c)},
            "operating_points": points,
            "note": "temperature and thresholds fitted on out-of-fold validation (single-member probabilities); "
                    "test = ensemble-mean probabilities from predictions.csv, scored once. Averaging members "
                    "softens test probabilities, so test answers are more conservative than on validation."}


def _fmt(v, pct=True):
    if v is None:
        return "–"
    return f"{100 * v:.0f}%" if pct else f"{v:.3f}"


def _mean(vals):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def render(rows: Dict[str, Dict[str, dict]], weak_target: str) -> str:
    """rows: run -> split -> result. Numbers are means over splits (AR folds) or the single split."""
    L = ["## Calibration (fitted on out-of-fold validation; test scored once)", "",
         "| run | T | val ECE raw → cal | test ECE raw → cal | test NLL raw → cal |", "|---|---|---|---|---|"]
    for run, splits in rows.items():
        rs = list(splits.values())
        g = lambda f: _mean([f(r) for r in rs])  # noqa: E731
        L.append(f"| {run} | {g(lambda r: r['temperature']):.2f} | {g(lambda r: r['val']['ece_raw']):.3f} → "
                 f"{g(lambda r: r['val']['ece_cal']):.3f} | {g(lambda r: r['test']['ece_raw']):.3f} → "
                 f"{g(lambda r: r['test']['ece_cal']):.3f} | {g(lambda r: r['test']['nll_raw']):.3f} → "
                 f"{g(lambda r: r['test']['nll_cal']):.3f} |")
    L += ["", "## Three-tier answers per precision target (thresholds fitted on validation)", "",
          "Coverage (precision). *val* = validation the thresholds were fitted on; *test* = held-out.", "",
          "| run | target | τ class / group | val: class | val: group | test: class | test: group | test: uncertain (top-3 hit) | test: confidently wrong |",
          "|---|---|---|---|---|---|---|---|---|"]
    for run, splits in rows.items():
        rs = list(splits.values())
        for tgt in rs[0]["operating_points"]:
            op = [r["operating_points"][tgt] for r in rs]
            g = lambda f: _mean([f(o) for o in op])  # noqa: E731
            cell = lambda part, tier: (f"{_fmt(g(lambda o: o[part]['coverage'][tier]))} "  # noqa: E731
                                       f"({_fmt(g(lambda o: o[part]['precision'][tier]))})")
            L.append(f"| {run} | {tgt} | {g(lambda o: o['thresholds']['tau_class']):.2f} / "
                     f"{g(lambda o: o['thresholds']['tau_group']):.2f} | {cell('val', 'class')} | "
                     f"{cell('val', 'group')} | {cell('test', 'class')} | {cell('test', 'group')} | "
                     f"{_fmt(g(lambda o: o['test']['coverage']['uncertain']))} "
                     f"({_fmt(g(lambda o: o['test']['uncertain_top3']))}) | "
                     f"{_fmt(g(lambda o: o['test']['confidently_wrong']))} |")
    L += ["", f"## Weak classes on test at target {weak_target} (summed over splits)", "",
          "class-correct / group-correct / uncertain (of which top-3 hit) / confidently wrong", "",
          "| run | " + " | ".join(WEAK) + " |", "|---" * (len(WEAK) + 1) + "|"]
    for run, splits in rows.items():
        cells = []
        for w in WEAK:
            acc = {k: 0 for k in ("n", "class_correct", "group_correct", "uncertain", "uncertain_top3_hit",
                                  "confidently_wrong")}
            for r in splits.values():
                for k, v in (r["operating_points"][weak_target]["test"]["weak_classes"].get(w) or {}).items():
                    acc[k] += v
            cells.append("–" if not acc["n"] else
                         f"n={acc['n']}: {acc['class_correct']} / {acc['group_correct']} / {acc['uncertain']} "
                         f"({acc['uncertain_top3_hit']}) / {acc['confidently_wrong']}")
        L.append(f"| {run} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main(argv=None) -> str:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--subdir", default="*", help="glob of split folders: 'fold*' (AR) or 'final'")
    ap.add_argument("--targets", default="0.6,0.7,0.8",
                    help="precision targets for class and group answers, one operating point each")
    ap.add_argument("--segments", type=int, default=None, help="calibrate on the k-segment test predictions")
    ap.add_argument("--runs-dir", default=str(V3_DIR / "runs"))
    ap.add_argument("--features-dir", default=str(V3_DIR / "features"))
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    from training.v3.head.features import load_feature_bank
    import yaml
    targets = [float(t) for t in a.targets.split(",")]
    rows = {}
    for run in a.runs:
        exp = Path(a.runs_dir) / run
        cfg = yaml.safe_load((exp / "config.yaml").read_text(encoding="utf-8"))
        bank = load_feature_bank(Path(a.features_dir), cfg["backbones"], with_xclip=False, log=lambda *_: None)
        rows[run] = {}
        for sd in sorted(p.parent for p in exp.glob(f"{a.subdir}/split.json")):
            r = calibrate_split(sd, Path(a.features_dir), torch.device(a.device), targets, bank=bank, segments=a.segments)
            name = "calibration.json" if not a.segments else f"calibration_{a.segments}seg.json"
            (sd / name).write_text(json.dumps(r, indent=1), encoding="utf-8")
            rows[run][sd.name] = r
    text = render(rows, f"{targets[-1]:.2f}")
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(text)
    return text


if __name__ == "__main__":
    main()
