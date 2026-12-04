"""
duplicates.py
=============
Content-duplicate map for the v3 corpus, used by every split to prevent train/test leakage.

UCF-Crime ships the same footage under several names, e.g.
* 49 of the 50 Event-Recognition Normals are byte-identical to Testing_Normal videos,
* ``Assault050_x264`` == ``Robbery138_x264`` (same file, two different labels),
* some Training_Normal videos equal Testing_Normal videos.

Two sources of evidence, merged into groups (union-find):
* identical SHA-256 on the Hub (``kaggle/video_list.json``; the Event-Recognition
  zip has no per-video hash, so it is covered by the next check),
* cosine similarity >= ``THRESHOLD`` of the flattened VideoMAE features
  (32 segments x 768). Exact copies score 1.0000; a few same-camera near-copies
  score 0.995-0.999 and are treated as duplicates too (conservative).

Written to ``data/duplicates.json``; rebuild with::

    venv-v3\\Scripts\\python -m training.v3.data.duplicates
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Set

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import DATA_DIR, V3_DIR  # noqa: E402

THRESHOLD = 0.995
DUP_FILE = DATA_DIR / "duplicates.json"


def build(features_dir: Path = V3_DIR / "features") -> dict:
    import torch
    from training.v3.head.features import load_feature_bank

    parent: Dict[str, str] = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b, why, pairs):
        pairs.append({"a": a, "b": b, "evidence": why})
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)

    pairs: List[dict] = []
    vl = json.loads((V3_DIR / "kaggle" / "video_list.json").read_text(encoding="utf-8"))["videos"]
    by_sha = defaultdict(list)
    for v in vl:
        if v.get("sha256") and v["collection"] != "event_normal_zip":
            by_sha[v["sha256"]].append(v["video_id"])
    for ids in by_sha.values():
        for other in ids[1:]:
            union(ids[0], other, "sha256", pairs)

    bank = load_feature_bank(features_dir, ["videomae"], with_xclip=False, log=lambda *_: None)
    x = torch.nn.functional.normalize(bank.x.reshape(len(bank), -1), dim=1)
    sim = torch.triu(x @ x.T, diagonal=1)
    for i, j in zip(*torch.where(sim >= THRESHOLD)):
        union(bank.video_ids[i], bank.video_ids[j], f"cos={float(sim[i, j]):.5f}", pairs)

    groups = defaultdict(list)
    for v in list(parent):
        groups[find(v)].append(v)
    groups = [sorted(g) for g in groups.values() if len(g) > 1]
    return {"threshold": THRESHOLD, "n_groups": len(groups), "groups": sorted(groups), "pairs": pairs}


def load_groups() -> List[List[str]]:
    if not DUP_FILE.exists():
        raise FileNotFoundError(f"{DUP_FILE} missing; run `python -m training.v3.data.duplicates` first")
    return json.loads(DUP_FILE.read_text(encoding="utf-8"))["groups"]


def purge_leaks(train: Iterable[str], test: Iterable[str], groups: List[List[str]]) -> Dict[str, List[str]]:
    """
    Returns ``{"keep": [...], "dropped_test_duplicate": [...], "dropped_train_duplicate": [...]}``:
    training videos whose content also appears in ``test`` are dropped, and within the
    training videos only the first (sorted) member of each duplicate group is kept.
    Test sets are never modified.
    """
    test_set: Set[str] = set(test)
    group_of = {v: tuple(g) for g in groups for v in g}
    keep, drop_test, drop_train, seen = [], [], [], set()
    for v in sorted(train):
        g = group_of.get(v)
        if g is None:
            keep.append(v)
        elif test_set & set(g):
            drop_test.append(v)
        elif g in seen:
            drop_train.append(v)
        else:
            seen.add(g)
            keep.append(v)
    return {"keep": keep, "dropped_test_duplicate": drop_test, "dropped_train_duplicate": drop_train}


if __name__ == "__main__":
    rep = build()
    DUP_FILE.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"{rep['n_groups']} duplicate groups -> {DUP_FILE}")
    for g in rep["groups"]:
        print("  ", g)
