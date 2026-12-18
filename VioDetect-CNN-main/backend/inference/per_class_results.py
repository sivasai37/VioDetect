"""Per-class results on Anomaly_Test (290 videos) for fast and accurate mode, from the saved test predictions.

Read-only and CPU-only: no GPU run, nothing written. Uses the backend's own bundle manifests (temperature, three-tier
thresholds), ``apply_temperature`` and ``decide``, and the binary threshold chosen on validation (target recall 0.95,
stored in ``binary_<segments>seg.json``). The ``[check]`` lines compare the totals with the official test scores.

    python -m inference.per_class_results        (from backend/)

Report: docs/v3_per_class_results.md.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))
import numpy as np  # noqa: E402
from inference.bundles import MODES, bundle_dir, read_manifest  # noqa: E402
from training.v3.head.calibrate import apply_temperature, decide  # noqa: E402

RUNS = BACKEND / "training" / "v3" / "runs"
out = {}
for mode in ("fast", "accurate"):
    spec, man = MODES[mode], read_manifest(bundle_dir(mode))
    classes = man["class_names"]
    normal = classes.index("NormalVideos")
    split = RUNS / spec["run"] / spec["split"]
    rows = list(csv.DictReader(open(split / spec["reference_predictions"], encoding="utf-8")))
    probs = np.array([[float(r[f"p_{c}"]) for c in classes] for r in rows])
    p = apply_temperature(probs, man["temperature"])
    binj = json.loads((split / f"binary_{man['segments']}seg.json").read_text(encoding="utf-8"))
    thr = binj["test"]["point"]["threshold"]
    flag = (1.0 - p[:, normal]) >= thr
    order = np.argsort(-p, axis=1)
    dec = decide(p, man["decision"]["thresholds"]) if man["decision"]["kind"] == "three_tier" else None
    per = defaultdict(lambda: defaultdict(int))
    for i, r in enumerate(rows):
        c = r["true"]
        y = classes.index(c)
        s = per[c]
        s["n"] += 1
        s["flag"] += int(flag[i])
        s["top1"] += int(order[i, 0] == y)
        s["top3"] += int(y in order[i, :3])
        if dec is not None:
            d = dec[i]
            s[d["tier"]] += 1
            if d["tier"] == "class":
                s["class_ok"] += int(d["answer"] == c)
    out[mode] = {"thr": thr, "per": per, "official": binj["test"]["point"]}
    tot_flag = sum(v["flag"] for k, v in per.items() if k != "NormalVideos")
    n_anom = sum(v["n"] for k, v in per.items() if k != "NormalVideos")
    print(f"[check] {mode}: n={len(rows)} thr={thr:.4f} recall={tot_flag}/{n_anom}={tot_flag / n_anom:.3f} "
          f"(official {binj['test']['point']['recall']:.3f}), FA={per['NormalVideos']['flag']}/{per['NormalVideos']['n']} "
          f"(official {binj['test']['point']['false_alarm_rate']:.3f}), tiers={'yes' if dec is not None else 'no'}")

classes = sorted(out["fast"]["per"], key=lambda c: (c == "NormalVideos", c))
print("\nclass|n|F flag|F top1|F top3|A flag|A top1|A top3|A class(ok)|A group|A uncertain")
T = defaultdict(int)
for c in classes:
    f, a = out["fast"]["per"][c], out["accurate"]["per"][c]
    print(f"{c}|{f['n']}|{f['flag']}|{f['top1']}|{f['top3']}|{a['flag']}|{a['top1']}|{a['top3']}|"
          f"{a['class']} ({a['class_ok']})|{a['group']}|{a['uncertain']}")
    for k, v in (("n", f["n"]), ("ff", f["flag"]), ("f1", f["top1"]), ("f3", f["top3"]), ("af", a["flag"]),
                 ("a1", a["top1"]), ("a3", a["top3"]), ("ac", a["class"]), ("aok", a["class_ok"]),
                 ("ag", a["group"]), ("au", a["uncertain"])):
        T[k] += v
print(f"ALL|{T['n']}|{T['ff']}|{T['f1']}|{T['f3']}|{T['af']}|{T['a1']}|{T['a3']}|{T['ac']} ({T['aok']})|{T['ag']}|{T['au']}")
