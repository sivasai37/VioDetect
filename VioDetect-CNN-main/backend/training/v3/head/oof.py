"""
oof.py
======
Rebuild out-of-fold (OOF) validation predictions of a finished ensemble run from its member
checkpoints and ``split.json``: every pool video is scored by the one member that did not train on it.

Used by distillation (soft targets) and calibration (temperature + thresholds fitted on validation only).
Test videos are never scored here.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np
import torch

from utils.constants import CLASS_NAMES
from training.v3.head.features import load_feature_bank
from training.v3.head.model import build_model


def load_member(path: Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    layout = [(b, ck["dims"][b]) for b in ck["backbones"]]
    m = build_model(ck["config"]["model"], ck["in_dim"], len(CLASS_NAMES), ck["normal_index"], layout=layout)
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval(), ck


def member_paths(split_dir: Path, n_members: int):
    return ([split_dir / f"member{m}" / "best.pt" for m in range(n_members)] if n_members > 1
            else [split_dir / "best.pt"])


def oof_predictions(split_dir: Path, features_dir: Path, device, ids: Optional[Sequence[str]] = None,
                    bank=None, segments: Optional[int] = None) -> Dict[str, Dict[str, np.ndarray]]:
    """video -> {"y", "probs", "seg"} for the run's validation (OOF) videos, optionally restricted to ``ids``.
    ``segments``: score with k of the cached segments (same rule as eval_segments / the app); default all.

    Raises if a requested video has no OOF prediction (e.g. a test video)."""
    from training.v3.head.train_head import predict, subsample_index   # local: train_head imports distill -> oof

    split = json.loads((split_dir / "split.json").read_text(encoding="utf-8"))
    members = split["members"]
    owner = {v: m for m, (_, va) in enumerate(members) for v in va}
    want = set(owner) if ids is None else set(ids)
    missing = sorted(want - set(owner))
    if missing:
        raise ValueError(f"{len(missing)} requested videos have no out-of-fold prediction, e.g. {missing[:3]}")

    paths = member_paths(split_dir, len(members))
    first = torch.load(paths[0], map_location="cpu", weights_only=True)
    if bank is None:
        bank = load_feature_bank(features_dir, first["backbones"], with_xclip=False, log=lambda *_: None)
    if first["feature_contract"] != bank.models:
        raise ValueError(f"{split_dir}: features on disk differ from the ones the run was trained on")

    out = {}
    for m, p in enumerate(paths):
        vids = [v for v in members[m][1] if v in want]
        if not vids:
            continue
        model, ck = load_member(p, device)
        idx = bank.indices(vids)
        x = bank.x[idx]
        if segments:
            x = x[:, subsample_index(x.shape[1], segments)]
        pred = predict(model, x, ck["config"], device)
        y = bank.labels[idx].numpy()
        for i, v in enumerate(vids):
            out[v] = {"y": int(y[i]), "probs": pred["probs"][i].astype(np.float32),
                      "seg": pred["seg_anomaly"][i].astype(np.float32)}
    return out
