"""
metrics.py
==========
Video-level metrics shared by Phase 3 training and Phase 6 evaluation.

14-class: accuracy, macro-F1, per-class precision / recall / F1, confusion matrix.
Binary (Violent = any class except NormalVideos): accuracy and F1 at p >= 0.5,
ROC-AUC. The binary score is passed in explicitly (e.g. 1 - P(Normal)), so the
same function scores the head, X-CLIP zero-shot and V2.
"""

from typing import Dict, List, Optional

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)


def classification_metrics(y_true: np.ndarray, probs: np.ndarray, class_names: List[str], normal_index: int,
                           binary_score: Optional[np.ndarray] = None) -> Dict[str, object]:
    y_true = np.asarray(y_true)
    probs = np.asarray(probs, dtype=np.float64)
    labels = list(range(len(class_names)))
    y_pred = probs.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    present = [i for i in labels if s[i] > 0]   # macro-F1 over classes present in y_true
    out = {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "per_class": {class_names[i]: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                                       "support": int(s[i])} for i in labels},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    score = 1.0 - probs[:, normal_index] if binary_score is None else np.asarray(binary_score, dtype=np.float64)
    out["binary"] = binary_metrics((y_true != normal_index).astype(int), score)
    return out


def binary_metrics(y_bin: np.ndarray, score: np.ndarray, threshold: float = 0.5) -> Dict[str, object]:
    y_bin = np.asarray(y_bin)
    pred = (np.asarray(score) >= threshold).astype(int)
    both = len(np.unique(y_bin)) == 2
    return {
        "n_violent": int(y_bin.sum()), "n_nonviolent": int((1 - y_bin).sum()),
        "accuracy": float(accuracy_score(y_bin, pred)),
        "f1": float(f1_score(y_bin, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_bin, score)) if both else None,
        "threshold": threshold,
    }


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def frame_level_auc(seg_scores: np.ndarray, num_frames: List[int], intervals: List[List[List[int]]]) -> Dict[str, object]:
    """
    Standard UCF-Crime frame-level ROC-AUC: every frame of every test video gets the score of
    the temporal segment it falls in (T equal segments, as in ``clip_sampling``) and the label
    1 inside an annotated anomalous interval ``[start, end]`` (inclusive), else 0. All frames
    of all videos are pooled into one ROC curve.
    """
    scores, labels = [], []
    for s, n, ivs in zip(seg_scores, num_frames, intervals):
        n = int(n)
        T = len(s)
        f = np.arange(n)
        scores.append(np.asarray(s)[np.minimum(f * T // n, T - 1)])
        lab = np.zeros(n, dtype=np.int8)
        for a, b in ivs or []:
            lab[max(0, a):min(n, b + 1)] = 1
        labels.append(lab)
    y, sc = np.concatenate(labels), np.concatenate(scores)
    return {"frame_auc": float(roc_auc_score(y, sc)) if len(np.unique(y)) == 2 else None,
            "n_frames": int(len(y)), "n_anomalous_frames": int(y.sum()), "n_videos": len(num_frames)}
