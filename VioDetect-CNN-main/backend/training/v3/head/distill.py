"""
distill.py
==========
Soft targets for knowledge distillation (Phase 4.3 deployment): a fast student head (e.g. SigLIP2-B
text-MIL) learns to copy a slow teacher ensemble (e.g. ``app_q2_mil_so400m``) on **training data only**.
Targets per video:

* ``probs``  -- teacher class probabilities (14), used with a temperature-scaled KL term,
* ``seg``    -- teacher per-segment anomaly probabilities (T), used to copy the anomaly timeline.

Two ways to pick the teacher prediction for a student training video (``train.distill.mode``):

* ``member`` (default): student member m is taught by teacher member m only. Both use the same member
  partition (checked), so teacher member m never trained on student member m's validation videos and the
  student's out-of-fold validation stays clean. The targets are the teacher's *in-sample* predictions on
  those training videos (sharper; the KD temperature softens them).
* ``oof``: each training video's target comes from the teacher member that held it out. The targets are
  honest predictions, **but** those teacher members trained on the student's validation videos, so the
  student's validation score is optimistically biased (used for app_d1..d3, 2026-12-05; kept only to
  reproduce them).

Leakage guard (both modes): the student's test videos must not appear anywhere in the teacher's training
pool, and the teacher is never run on a test video here.
"""

from pathlib import Path
from typing import Dict, List, Sequence

import json

import numpy as np
import torch

from training.v3.head.features import load_feature_bank
from training.v3.head.oof import load_member, member_paths

Targets = Dict[str, Dict[str, np.ndarray]]


def _teacher(teacher_split_dir: Path, features_dir: Path, student_test: Sequence[str]):
    split = json.loads((teacher_split_dir / "split.json").read_text(encoding="utf-8"))
    members = split["members"]
    teacher_pool = {v for tr, va in members for v in list(tr) + list(va)}
    leak = sorted(teacher_pool & set(student_test))
    if leak:
        raise ValueError(f"teacher was trained on {len(leak)} of the student's test videos, e.g. {leak[:3]}")
    paths = member_paths(teacher_split_dir, len(members))
    first = torch.load(paths[0], map_location="cpu", weights_only=True)
    bank = load_feature_bank(features_dir, first["backbones"], with_xclip=False, log=lambda *_: None)
    if first["feature_contract"] != bank.models:
        raise ValueError("teacher features on disk differ from the ones the teacher was trained on")
    return members, paths, bank, first["backbones"]


def _predict_targets(path: Path, vids: List[str], bank, device) -> Targets:
    from training.v3.head.train_head import predict          # local import: train_head imports this module
    model, ck = load_member(path, device)
    pred = predict(model, bank.x[bank.indices(vids)], ck["config"], device)
    return {v: {"probs": pred["probs"][i].astype(np.float32), "seg": pred["seg_anomaly"][i].astype(np.float32)}
            for i, v in enumerate(vids)}


def teacher_targets(teacher_split_dir: Path, features_dir: Path, ids: Sequence[str], student_test: Sequence[str],
                    device, log=print) -> Targets:
    """``oof`` mode: out-of-fold teacher predictions for ``ids`` (the student's training pool)."""
    members, paths, bank, bbs = _teacher(teacher_split_dir, features_dir, student_test)
    owner = {v: m for m, (_, va) in enumerate(members) for v in va}
    missing = sorted(set(ids) - set(owner))
    if missing:
        raise ValueError(f"{len(missing)} student training videos have no out-of-fold teacher prediction, "
                         f"e.g. {missing[:3]}")
    want, out = set(ids), {}
    for m, p in enumerate(paths):
        vids = [v for v in members[m][1] if v in want]
        if vids:
            out.update(_predict_targets(p, vids, bank, device))
    log(f"  distill (oof): {len(out)} out-of-fold teacher targets from {teacher_split_dir} "
        f"({len(paths)} members, backbones {bbs}); NOTE: student validation is optimistic in this mode")
    return out


def member_targets(teacher_split_dir: Path, features_dir: Path, student_members, student_test: Sequence[str],
                   device, log=print) -> List[Targets]:
    """``member`` mode: one target dict per student member m, from teacher member m on that member's
    training videos. Requires teacher member m to have never trained on student member m's validation."""
    members, paths, bank, bbs = _teacher(teacher_split_dir, features_dir, student_test)
    if len(members) != len(student_members):
        raise ValueError(f"teacher has {len(members)} members, student {len(student_members)}")
    out = []
    for m, (tr, va) in enumerate(student_members):
        seen = set(members[m][0]) & set(va)
        if seen:
            raise ValueError(f"teacher member {m} trained on {len(seen)} of student member {m}'s validation "
                             f"videos, e.g. {sorted(seen)[:3]}")
        out.append(_predict_targets(paths[m], list(tr), bank, device))
    log(f"  distill (member): teacher member m -> student member m, {sum(len(t) for t in out)} targets from "
        f"{teacher_split_dir} ({len(paths)} members, backbones {bbs})")
    return out
