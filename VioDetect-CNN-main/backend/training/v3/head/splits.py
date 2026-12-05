"""
splits.py
=========
Train / val / test video lists for the Phase 3 head.

* ``ar``      -- Action-Recognition fold k (official train_00k / test_00k). Primary
                 14-class benchmark, mean +/- std over the 4 folds.
* ``anomaly`` -- official Anomaly_Train vs Anomaly_Test (290 videos): binary
                 Violent / Non-Violent accuracy, ROC-AUC and frame-level AUC.
* ``final``   -- the deployed app model (Phase 4.2): train on *every* video with features
                 that is not in Anomaly_Test, test on Anomaly_Test (290). Its Anomaly_Test
                 scores are therefore honest held-out numbers.
* ``v2``      -- V2's exact 569 train / 42 val / 43 test videos, for the direct
                 comparison with V2 (65.12 %). Used unmodified, so the comparison is exact.

For ``ar`` and ``anomaly``, training videos whose content duplicates a test video are
removed and duplicate copies inside the training pool are collapsed (``data/duplicates.py``);
test sets are never changed. Validation is carved out of the cleaned train pool, either
as one stratified hold-out or as ``k`` stratified folds (ensemble members, out-of-fold
validation), so test videos never influence training or model selection.
"""

from typing import Dict, List

from sklearn.model_selection import StratifiedKFold, train_test_split

from training.v3.data import v2_split
from training.v3.data.duplicates import load_groups, purge_leaks
from training.v3.data.ucf_splits import load_anomaly_split, load_ar_folds

from .features import FeatureBank


def official_lists(protocol: str, fold: int = None) -> Dict[str, List[str]]:
    if protocol == "ar":
        if fold not in (1, 2, 3, 4):
            raise ValueError("protocol 'ar' needs fold in 1..4")
        folds = load_ar_folds()
        return {k: sorted(v for v, f in folds.items() if f.get(fold) == k) for k in ("train", "test")}
    if protocol in ("anomaly", "final"):
        an = load_anomaly_split()
        return {k: sorted(v for v, s in an.items() if s == k) for k in ("train", "test")}
    raise ValueError(f"Unknown protocol {protocol!r}")


def _check_disjoint(train, val, test) -> None:
    for a, b, name in ((train, val, "train/val"), (train, test, "train/test"), (val, test, "val/test")):
        if set(a) & set(b):
            raise AssertionError(f"{name} overlap: {sorted(set(a) & set(b))[:5]}")


def make_split(bank: FeatureBank, protocol: str, fold: int = None, val_frac: float = 0.15,
               seed: int = 42, ensemble_k: int = 1) -> Dict[str, object]:
    """
    Returns train / val / test ID lists plus ``members``: a list of (train, val) pairs,
    one per ensemble member (a single pair when ``ensemble_k == 1``).
    """
    if protocol == "v2":
        s = v2_split.load()
        if ensemble_k != 1:
            raise ValueError("protocol 'v2' uses V2's fixed validation set; ensemble_k must be 1")
        missing = {k: [v for v in s[k] if not bank.has(v)] for k in ("train", "val", "test")}
        if any(missing.values()):
            raise RuntimeError(f"V2 videos without features: {missing}")
        _check_disjoint(s["train"], s["val"], s["test"])
        return {"protocol": "v2", "fold": None, "train": s["train"], "val": s["val"], "test": s["test"],
                "members": [(s["train"], s["val"])],
                "test_subsets": {"v2_test_not_in_anomaly_test": s["test_not_in_anomaly_test"]},
                "v2_test_predictions": s["v2_test_predictions"],
                "missing": {k: 0 for k in missing}, "purged": {}}

    lists = official_lists(protocol, fold)
    if protocol == "final":
        test_set = set(lists["test"])
        lists["train"] = sorted(v for v in bank.video_ids if v not in test_set)
    missing = {k: [v for v in ids if not bank.has(v)] for k, ids in lists.items()}
    test = [v for v in lists["test"] if bank.has(v)]
    purge = purge_leaks([v for v in lists["train"] if bank.has(v)], test, load_groups())
    pool = purge["keep"]
    y = bank.labels[bank.indices(pool)].tolist()

    if ensemble_k > 1:
        skf = StratifiedKFold(n_splits=ensemble_k, shuffle=True, random_state=seed)
        members = [([pool[i] for i in tr], [pool[i] for i in va]) for tr, va in skf.split(pool, y)]
        train, val = pool, sorted(v for _, va in members for v in va)       # val = out-of-fold union
    else:
        train, val = train_test_split(pool, test_size=val_frac, random_state=seed, stratify=y)
        train, val = sorted(train), sorted(val)
        members = [(train, val)]
    for tr, va in members:
        _check_disjoint(tr, va, test)
    return {"protocol": protocol, "fold": fold, "train": train, "val": val, "test": test, "members": members,
            "test_subsets": {}, "missing": {k: len(v) for k, v in missing.items()},
            "missing_examples": {k: v[:10] for k, v in missing.items()},
            "purged": {k: v for k, v in purge.items() if k != "keep"}}
