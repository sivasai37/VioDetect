"""
make_bundles.py
===============
Builds the app's model bundles (see bundles.py) from the finished training runs.

    venv-v3\\Scripts\\python -m inference.make_bundles                 (from backend/)
    venv-v3\\Scripts\\python -m inference.make_bundles --mode fast --force

Source files are copied, never moved. An existing bundle is only replaced with ``--force``, and the old
one is moved to ``model/v3/_old/<mode>_<timestamp>/`` (nothing is deleted).
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import torch  # noqa: E402

from inference.bundles import BUNDLE_FORMAT, BUNDLE_ROOT, MODES, bundle_dir, sha256_file, subsample_index  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402
from training.v3.head.features import BACKBONE_DIRS  # noqa: E402
from training.v3.head.groups import GROUP_NAMES, GROUPS  # noqa: E402
from training.v3.head.model import TEXT_MODELS  # noqa: E402
from training.v3.head.text_prompts import text_path  # noqa: E402
from utils.constants import CLASS_NAMES  # noqa: E402


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001 -- provenance only
        return "unknown"


def build(mode: str, runs_dir: Path, root: Path, force: bool) -> Path:
    spec = MODES[mode]
    src = runs_dir / spec["run"] / spec["split"]
    members = sorted(src.glob("member*/best.pt"))
    if not members:
        raise FileNotFoundError(f"no member*/best.pt under {src}")
    cal = json.loads((src / spec["calibration"]).read_text(encoding="utf-8"))
    ens = json.loads((src / "ensemble.json").read_text(encoding="utf-8"))
    if ens.get("combine") != "mean of softmax probs":
        raise ValueError(f"{src}: unexpected ensemble rule {ens.get('combine')!r}")

    cks = [torch.load(p, map_location="cpu", weights_only=True) for p in members]
    ck0 = cks[0]
    for p, ck in zip(members, cks):
        for k in ("backbones", "dims", "in_dim", "num_segments", "feature_contract", "class_names", "normal_index"):
            if ck[k] != ck0[k]:
                raise ValueError(f"{p}: {k} differs from {members[0]}")
    if list(ck0["class_names"]) != list(CLASS_NAMES):
        raise ValueError(f"{src}: class names differ from utils.constants.CLASS_NAMES")
    T = int(ck0["num_segments"])
    k = int(spec["segments"])
    if cal["segments"] not in (k, T):
        raise ValueError(f"{src / spec['calibration']}: fitted at {cal['segments']} segments, mode uses {k}")

    out = bundle_dir(mode, root)
    if out.exists():
        if not force:
            raise FileExistsError(f"{out} exists; pass --force to replace it (the old one is moved to _old/)")
        old = root / "_old" / f"{mode}_{time.strftime('%Y%m%d_%H%M%S')}"
        old.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(out), str(old))
        print(f"moved previous bundle to {old}")
    (out / "members").mkdir(parents=True)

    files = {}
    for i, p in enumerate(members):
        rel = f"members/member{i}.pt"
        shutil.copy2(p, out / rel)
        files[rel] = sha256_file(out / rel)
    model_type = ck0["config"]["model"]["type"]
    if model_type in TEXT_MODELS:
        tb = ck0["config"]["model"].get("text_backbone", "siglip")
        shutil.copy2(text_path(BACKBONE_DIRS["siglip" if tb == "siglip_person" else tb]), out / "text_embeddings.pt")
        files["text_embeddings.pt"] = sha256_file(out / "text_embeddings.pt")

    op = spec["operating_point"]
    binary = None
    bpath = src / f"binary_{k}seg.json"
    if spec.get("binary_target") and bpath.exists():
        b = json.loads(bpath.read_text(encoding="utf-8"))
        if abs(b["temperature"] - float(cal["temperature"])) > 1e-12 or b["segments"] != k:
            raise ValueError(f"{bpath} was fitted with another temperature/segment count; refit it")
        vp = b["val"]["points"][spec["binary_target"]]
        binary = {"threshold": vp["threshold"], "target_recall": float(spec["binary_target"]),
                  "fitted_on": "validation (out-of-fold, final protocol)", "file": bpath.name,
                  "val": {k_: vp[k_] for k_ in ("recall", "false_alarm_rate", "precision")}}
    manifest = {
        "format": BUNDLE_FORMAT,
        "mode": mode,
        "name": spec["run"],
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": {"run": spec["run"], "split": spec["split"], "dir": str(src), "git_commit": git_commit(),
                   "calibration": spec["calibration"], "reference_predictions": spec["reference_predictions"]},
        "model_type": model_type,
        "backbones": ck0["backbones"],
        "dims": ck0["dims"],
        "in_dim": ck0["in_dim"],
        "feature_contract": ck0["feature_contract"],         # backbone -> model_id, model_revision, extractor_version
        "base_segments": T,
        "segments": k,
        "segment_index": subsample_index(T, k),              # which of the T training segment positions are used
        "mil_topk": int(ck0["config"]["train"]["mil_topk"]),
        "ensemble": {"members": len(members), "combine": ens["combine"]},
        "class_names": list(CLASS_NAMES),
        "normal_index": int(ck0["normal_index"]),
        "groups": GROUPS,
        "group_names": GROUP_NAMES,
        "temperature": float(cal["temperature"]),
        "calibration_fitted_at_segments": int(cal["segments"]),
        "decision": ({"kind": "three_tier", "operating_point": op,
                      "thresholds": cal["operating_points"][op]["thresholds"]}
                     if op else {"kind": "top3_only"}),
        "binary_threshold": binary["threshold"] if binary else None,
        "binary": binary,                                     # Phase 7.3, inference/fit_binary.py
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"{mode}: {len(members)} members from {src} -> {out}")
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=list(MODES), action="append", help="default: all modes")
    ap.add_argument("--runs-dir", default=str(V3_DIR / "runs"))
    ap.add_argument("--root", default=str(BUNDLE_ROOT))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    for mode in a.mode or list(MODES):
        build(mode, Path(a.runs_dir), Path(a.root), a.force)


if __name__ == "__main__":
    main()
