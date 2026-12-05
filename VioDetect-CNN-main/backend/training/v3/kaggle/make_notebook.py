"""
make_notebook.py
================
Generates the Kaggle feature-extraction notebook for VioDetect v3.

* ``video_list.json`` -- exactly the Phase 1 corpus (same IDs, same frozen
  Training_Normal sample), with Hub path, size and SHA-256 per video, so Kaggle
  streams and verifies each video straight from Hugging Face.
* ``viodetect_v3_features.ipynb`` -- embeds the extraction modules from
  ``backend/training/v3/extract/`` verbatim (single source of truth) plus the
  video list, then runs ``extract_features.py``.

Re-run after changing any extraction module::

    venv-v3\\Scripts\\python training\\v3\\kaggle\\make_notebook.py [--variant base|large|all]
"""

import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import DATA_DIR, V3_DIR  # noqa: E402
from training.v3.data.ucf_splits import (  # noqa: E402
    ANOMALY_CLASSES, EVENT_NORMAL_ZIP, NORMAL_CLASS, SPLIT_REPO, SPLIT_REVISION, VIDEO_REPO,
    VIDEO_REVISION, load_anomaly_split, make_video_id,
)

KAGGLE_DIR = V3_DIR / "kaggle"
EXTRACT_DIR = V3_DIR / "extract"
CODE_FILES = ["clip_sampling.py", "video_io.py", "backbones.py", "extract_features.py"]
VARIANTS = {
    # name: notebook file, backbones, tar tag, GPU shards for the full run, title
    "base": {"file": "viodetect_v3_features.ipynb", "backbones": "videomae,siglip,xclip", "tag": "",
             "shards": 1, "title": "VideoMAE-B Kinetics, SigLIP2-B, X-CLIP-B/32 zero-shot"},
    "so400m": {"file": "viodetect_v3_features_so400m.ipynb", "backbones": "siglip_so400m",
               "tag": "so400m_", "shards": 2, "title": "SigLIP2-so400m/14-384"},
    "large": {"file": "viodetect_v3_features_large.ipynb", "backbones": "videomae_large,siglip_so400m",
              "tag": "large_", "shards": 2, "title": "VideoMAE-L Kinetics, SigLIP2-so400m/14-384"},
    "person": {"file": "viodetect_v3_features_person.ipynb", "backbones": "siglip_person", "tag": "person_",
               "shards": 2, "title": "Person-centric crops (RT-DETR R50, Apache-2.0) -> SigLIP2-B"},
}
VIDEO_LIST = KAGGLE_DIR / "video_list.json"


def build_video_list() -> dict:
    siblings = json.loads((DATA_DIR / "hub_listing.json").read_text(encoding="utf-8"))
    state = json.loads((DATA_DIR / "download_state.json").read_text(encoding="utf-8"))
    selected_train_normal = set(state["train_normal_selection"])
    anomaly_split = load_anomaly_split()

    videos = []
    for s in siblings:
        parts = s["rfilename"].split("/")
        if len(parts) != 3 or parts[0] != "videos":
            continue
        folder, filename = parts[1], parts[2]
        stem = filename.rsplit(".", 1)[0]
        if folder in ANOMALY_CLASSES:
            vid, cls, coll = make_video_id("anomaly", stem), folder, "anomaly"
        elif folder == "Testing_Normal":
            vid, cls, coll = make_video_id("test_normal", stem), NORMAL_CLASS, "test_normal"
        elif folder == "Training_Normal":
            vid, cls, coll = make_video_id("train_normal", stem), NORMAL_CLASS, "train_normal"
            if vid not in selected_train_normal:
                continue
        else:
            continue
        videos.append({"video_id": vid, "class_name": cls, "collection": coll,
                       "anomaly_split": anomaly_split.get(vid),
                       "hub_repo": VIDEO_REPO, "hub_revision": VIDEO_REVISION, "hub_path": s["rfilename"],
                       "size": s.get("size"), "sha256": (s.get("lfs") or {}).get("sha256")})

    zmeta = next(x for x in requests.get(
        f"https://huggingface.co/api/datasets/{SPLIT_REPO}/revision/{SPLIT_REVISION}?blobs=true",
        timeout=60).json()["siblings"] if x["rfilename"] == EVENT_NORMAL_ZIP)
    videos.append({"video_id": "_event_normal_zip", "class_name": NORMAL_CLASS,
                   "collection": "event_normal_zip", "anomaly_split": None,
                   "hub_repo": SPLIT_REPO, "hub_revision": SPLIT_REVISION, "hub_path": EVENT_NORMAL_ZIP,
                   "size": zmeta.get("size"), "sha256": (zmeta.get("lfs") or {}).get("sha256")})
    videos.sort(key=lambda v: (v["collection"], v["video_id"]))
    counts = {}
    for v in videos:
        counts[v["collection"]] = counts.get(v["collection"], 0) + 1
    return {"metadata": {"source": "backend/training/v3/kaggle/make_notebook.py", "counts": counts,
                         "total_bytes": sum(v["size"] or 0 for v in videos)}, "videos": videos}


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": _lines(text)}


def _lines(text: str) -> list:
    lines = text.strip("\n").split("\n")
    return [l + "\n" for l in lines[:-1]] + [lines[-1]]


def build_notebook(video_list_json: str, variant: str = "base") -> dict:
    v = VARIANTS[variant]
    tar_prefix = f"features_v3_{v['tag']}"
    cells = [
        md(f"""
# VioDetect v3 — Feature extraction (Kaggle): {v['title']}

Streams UCF-Crime videos from Hugging Face one at a time, extracts frozen features,
deletes each video, and saves everything to `.tar` files in the Output tab.

**Before running:** Settings → Accelerator → **GPU T4 x2**, Settings → **Internet ON**,
Add-ons → Secrets → `HF_TOKEN` attached. Full guide: `docs/v3_kaggle_guide.md` in the repo.

Generated by `backend/training/v3/kaggle/make_notebook.py --variant {variant}` — do not edit the code cells by hand.
"""),
        md("## 1. Settings — change only `MODE`"),
        code(f"""
MODE = "timing"    # "timing" = 20-video test run on one GPU.  "full" = every video.
MAX_HOURS = 11.0   # stop cleanly before Kaggle's 12-hour limit (the output is still saved)
WORKERS = 3        # parallel download + decode processes (per GPU shard)
BATCH_CLIPS = 8    # clips per GPU batch
BACKBONES = "{v['backbones']}"
SHARDS = {v['shards']}         # full run: one process per GPU (T4 x2 -> 2)
"""),
        md("## 2. Check GPU and disk"),
        code("""
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /tmp /kaggle/working | cat
"""),
        md("## 3. Install pinned libraries"),
        code("""
!pip install -q decord==0.6.0 transformers==4.53.3
import torch, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "| CUDA:", torch.cuda.is_available(),
      "| GPUs:", torch.cuda.device_count())
assert torch.cuda.is_available(), "GPU is OFF. Settings -> Accelerator -> GPU T4 x2, then run again."
"""),
        md("## 4. Load your Hugging Face token from Kaggle Secrets"),
        code("""
import os
try:
    from kaggle_secrets import UserSecretsClient
    os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
    print("HF_TOKEN loaded from Kaggle Secrets.")
except Exception as e:
    print("WARNING: no HF_TOKEN secret attached (public data still works, downloads may be rate-limited):", e)
"""),
        md("## 5. Write the extraction code (identical to the repo's `backend/training/v3/extract/`)"),
        code("!mkdir -p /tmp/v3_code /tmp/viodetect"),
    ]
    for name in CODE_FILES:
        src = (EXTRACT_DIR / name).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile /tmp/v3_code/{name}\n{src}"))
    cells.append(code(f"%%writefile /tmp/v3_code/video_list.json\n{video_list_json}"))
    cells += [
        md("""
## 6. Run

Previous outputs attached under **Add Input → Your Work** are picked up automatically
(`--resume-from /kaggle/input`), so a second run only processes what is missing.
The full run starts one process per GPU (`SHARDS`); each writes its own `.tar`.
"""),
        code(f"""
import subprocess, sys
n = 1 if MODE == "timing" else SHARDS
procs = []
for i in range(n):
    out = f"/tmp/viodetect/s{{i}}"
    tar_path = f"/kaggle/working/{tar_prefix}{{MODE}}" + (f"_s{{i}}" if n > 1 else "") + ".tar"
    cmd = ["python", "/tmp/v3_code/extract_features.py", "--video-list", "/tmp/v3_code/video_list.json",
           "--out-dir", f"{{out}}/features", "--tmp-dir", f"{{out}}/tmp", "--backbones", BACKBONES,
           "--workers", str(WORKERS), "--batch-clips", str(BATCH_CLIPS), "--max-hours", str(MAX_HOURS),
           "--resume-from", "/kaggle/input", "--tar", tar_path]
    if MODE == "timing":
        cmd.append("--timing")
    if n > 1:
        cmd += ["--shard", f"{{i}}/{{n}}"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i))
    print(" ".join(cmd))
    log = open(f"/kaggle/working/run_{{MODE}}_s{{i}}.log", "w")
    procs.append((subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log))
import time
while any(p.poll() is None for p, _ in procs):
    time.sleep(60)
    for i in range(n):
        tail = open(f"/kaggle/working/run_{{MODE}}_s{{i}}.log").read().strip().splitlines()[-1:]
        print(f"shard {{i}}:", tail[0][:160] if tail else "")
for p, log in procs:
    log.close()
print("exit codes:", [p.returncode for p, _ in procs])
"""),
        md("## 7. Results"),
        code("""
import glob, json, shutil
for path in sorted(glob.glob("/tmp/viodetect/s*/_logs/*/run_summary.json")):
    summary = json.load(open(path))
    shutil.copy(path, f"/kaggle/working/run_summary_{MODE}_{summary['run_id']}.json")
    print(json.dumps({k: summary[k] for k in summary if k not in ("env", "sanity")}, indent=1))
    for row in summary.get("sanity", []):
        extra = (f" frames with a person={row['frames_with_person']:.0%}"
                 if row.get("frames_with_person") is not None else "")
        print(f"{row['class']:<13} VideoMAE-K400 top3={row['videomae_k400_top3']}{extra}")
!ls -lh /kaggle/working
"""),
    ]
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "kaggle": {"accelerator": "nvidiaTeslaT4", "isInternetEnabled": True, "isGpuEnabled": True,
                       "language": "python", "sourceType": "notebook"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS) + ["all"], default="all")
    args = ap.parse_args()
    KAGGLE_DIR.mkdir(parents=True, exist_ok=True)
    vl = build_video_list()
    vl_json = json.dumps(vl, indent=0)
    VIDEO_LIST.write_text(vl_json, encoding="utf-8")
    print(f"Wrote {VIDEO_LIST} {vl['metadata']}")
    for name in (VARIANTS if args.variant == "all" else [args.variant]):
        path = KAGGLE_DIR / VARIANTS[name]["file"]
        path.write_text(json.dumps(build_notebook(vl_json, name), indent=1), encoding="utf-8")
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
