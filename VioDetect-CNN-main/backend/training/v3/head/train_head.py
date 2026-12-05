"""
train_head.py
=============
Phase 3 of VioDetect v3: train a small temporal MIL head on cached frozen features.

Protocols (``split.protocol``, see ``splits.py``): ``ar`` (4 official folds, primary
14-class benchmark), ``anomaly`` (Anomaly_Train -> Anomaly_Test, binary + frame-level AUC),
``final`` (all non-Anomaly_Test videos -> Anomaly_Test; the deployed app model) and ``v2``
(V2's exact 569/42/43 videos, direct comparison with V2).

``train.eval_segments`` (e.g. [16, 8]) additionally scores the test set with fewer segments,
taken from the cached 32 at the positions nearest to k equal segment centres. This
approximates running the app with k segments (cost scales with k); results appear as systems
``model@<k>seg`` and in ``predictions_<k>seg.csv``.

Every run gets its own folder ``training/v3/runs/<exp-name>/`` (never overwritten):

    config.yaml                 resolved config (defaults + YAML + CLI overrides)
    <fold>/split.json           exact train / val / test IDs, purged duplicates, missing counts
    <fold>/[member<m>/]history.jsonl  per-epoch train vs val loss / accuracy / macro-F1 / ROC-AUC
    <fold>/[member<m>/]curves.png     train-vs-val curves, selected epoch(s) marked
    <fold>/[member<m>/]best.pt        final weights (+ config + feature contract)
    <fold>/test_metrics.json    head vs X-CLIP zero-shot (and V2 for protocol v2), same test videos
    <fold>/predictions.csv      per-video probabilities and scores
    summary.json / summary.md   mean +/- std over folds, per-class F1, confusion matrix
    confusion_matrix.png        test confusion matrix pooled over folds

Model selection (early stopping, checkpoint choice, comparing configs) uses validation
data only -- a stratified hold-out of the train list, or out-of-fold predictions when
``train.ensemble_k > 1``. Test videos are scored once, after training.

Selection options (``train``):
* ``select``: ``macro_f1`` (ties -> lower val loss) or ``val_loss``
* ``avg_top_k``: average the weights of the k best epochs (k=1: best epoch only)
* ``ensemble_k``: train k members on k stratified folds of the train list (each with its
  own validation fold) and average their test probabilities

Examples (from backend/, venv-v3)::

    venv-v3\\Scripts\\python -m training.v3.head.train_head --config training\\v3\\head\\configs\\mil_videomae_siglip.yaml
    venv-v3\\Scripts\\python -m training.v3.head.train_head --config training\\v3\\head\\configs\\mil_videomae_siglip.yaml \\
        --protocol anomaly
"""

import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import SEED, V3_DIR, seed_everything, setup_env  # noqa: E402

setup_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.data.ucf_splits import load_temporal_annotations  # noqa: E402
from training.v3.head.features import BACKBONE_DIRS, NORMAL_INDEX, load_feature_bank  # noqa: E402
from training.v3.head.metrics import classification_metrics, frame_level_auc, softmax  # noqa: E402
from training.v3.head.model import build_model, count_parameters, masked_topk_mean  # noqa: E402
from training.v3.head.splits import make_split  # noqa: E402

DEFAULTS = {
    "backbones": ["videomae"],
    "model": {"type": "mil", "hidden": 128, "attn_hidden": 64, "temporal_kernel": 3,
              "dropout": 0.5, "input_dropout": 0.2},
    "train": {"epochs": 150, "batch_size": 32, "lr": 1.0e-3, "weight_decay": 0.05, "warmup_epochs": 5,
              "patience": 25, "label_smoothing": 0.1, "class_weights": "balanced", "mil_weight": 0.5,
              "mil_topk": 3, "grad_clip": 1.0, "select": "macro_f1", "avg_top_k": 1, "ensemble_k": 1,
              "eval_segments": [],
              # knowledge distillation from a finished teacher run (see distill.py), e.g.
              # {teacher: app_q2_mil_so400m, alpha: 0.5, temperature: 2.0, seg_weight: 0.5, mode: member}
              "distill": None},
    "augment": {"crop_min": 0.5, "seg_drop": 0.1, "noise": 0.05},
    "split": {"protocol": "ar", "folds": [1, 2, 3, 4], "val_frac": 0.15},
    "seed": SEED,
}
SYSTEMS = ("model", "xclip_zeroshot", "v2")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def deep_update(base: dict, upd: dict, strict: bool = True) -> dict:
    """Unknown keys are errors (typos), except inside ``model``: each head type has its own options."""
    out = copy.deepcopy(base)
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v, strict=strict and k != "model")
        elif strict and k not in out:
            raise KeyError(f"Unknown config key: {k}")
        else:
            out[k] = v
    return out


def resolve_config(args) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if args.config:
        cfg = deep_update(cfg, yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {})
    if args.protocol:
        cfg["split"]["protocol"] = args.protocol
    if args.folds:
        cfg["split"]["folds"] = [int(f) for f in args.folds.split(",")]
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.ensemble_k is not None:
        cfg["train"]["ensemble_k"] = args.ensemble_k
    if cfg["split"]["protocol"] in ("anomaly", "final", "v2"):
        cfg["split"]["folds"] = [0]          # single fixed split
    if cfg["split"]["protocol"] == "v2":
        cfg["train"]["ensemble_k"] = 1       # V2's own validation set
    if cfg["train"]["select"] not in ("macro_f1", "val_loss"):
        raise ValueError("train.select must be macro_f1 or val_loss")
    return cfg


# ---------------------------------------------------------------------------
# Augmentation (training only, on cached features)
# ---------------------------------------------------------------------------

def augment(x: torch.Tensor, aug: dict, feat_std: torch.Tensor, min_valid: int, gen: torch.Generator,
            aux: torch.Tensor = None):
    """Random temporal crop (re-sampled to T), segment dropout and feature noise. Returns (x, mask).

    ``aux`` ([B, T], e.g. a teacher's per-segment targets) gets the same temporal crop; then (x, mask, aux).
    """
    B, T, _ = x.shape
    dev = x.device
    if aug["crop_min"] < 1.0:
        lo = max(1, math.ceil(aug["crop_min"] * T))
        L = torch.randint(lo, T + 1, (B,), generator=gen)
        start = (torch.rand(B, generator=gen) * (T - L + 1).float()).long()
        idx = start[:, None] + (torch.arange(T)[None, :] * L[:, None]) // T          # [B, T] in [start, start+L)
        x = torch.gather(x, 1, idx.to(dev)[..., None].expand_as(x))
        if aux is not None:
            aux = torch.gather(aux, 1, idx.to(aux.device))
    mask = torch.rand(B, T, generator=gen) >= aug["seg_drop"]
    mask[mask.sum(1) < min_valid] = True
    if aug["noise"] > 0:
        x = x + aug["noise"] * feat_std.to(dev) * torch.randn(x.shape, generator=gen).to(dev)
    return (x, mask.to(dev)) if aux is None else (x, mask.to(dev), aux)


def subsample_index(T: int, k: int) -> list:
    """Indices of the cached segments nearest to the centres of k equal segments (k=16 of 32 -> 1,3,...,31)."""
    if not 1 <= k <= T:
        raise ValueError(f"eval_segments {k} must be in 1..{T}")
    return [min(T - 1, int((i + 0.5) * T / k)) for i in range(k)]


# ---------------------------------------------------------------------------
# Loss / prediction
# ---------------------------------------------------------------------------

def compute_loss(out: dict, y: torch.Tensor, mask: torch.Tensor, cfg: dict, class_w: torch.Tensor,
                 teacher: dict = None):
    """Cross-entropy (+ MIL anomaly loss). With ``teacher`` ({"probs": [B, C], "seg": [B, T]}) and
    ``train.distill``: (1 - alpha) * CE + alpha * T^2 * KL(teacher_T || student_T)
    + seg_weight * BCE(student segment anomaly logits, teacher segment anomaly probs) over valid segments."""
    t = cfg["train"]
    loss = F.cross_entropy(out["video_logits"], y, weight=class_w, label_smoothing=t["label_smoothing"])
    d = t.get("distill")
    if teacher is not None and d:
        T, a = float(d.get("temperature", 2.0)), float(d.get("alpha", 0.5))
        target = torch.softmax(torch.log(teacher["probs"].clamp_min(1e-8)) / T, -1)
        kd = F.kl_div(F.log_softmax(out["video_logits"] / T, -1), target, reduction="batchmean") * T * T
        loss = (1 - a) * loss + a * kd
        sw = float(d.get("seg_weight", 0.0))
        if sw > 0:
            bce = F.binary_cross_entropy_with_logits(out["seg_anomaly"], teacher["seg"], reduction="none")
            loss = loss + sw * (bce * mask).sum() / mask.sum().clamp_min(1)
    if t["mil_weight"] > 0:
        video_anom = masked_topk_mean(out["seg_anomaly"], mask, t["mil_topk"])
        loss = loss + t["mil_weight"] * F.binary_cross_entropy_with_logits(video_anom, (y != NORMAL_INDEX).float())
    return loss


@torch.no_grad()
def predict(model, x: torch.Tensor, cfg: dict, device, batch: int = 256) -> dict:
    model.eval()
    out = {k: [] for k in ("probs", "anomaly", "seg_anomaly", "seg_p_violent", "attention")}
    for b in range(0, x.shape[0], batch):
        xb = x[b:b + batch].to(device)
        mask = torch.ones(xb.shape[:2], dtype=torch.bool, device=device)
        o = model(xb, mask)
        out["probs"].append(torch.softmax(o["video_logits"], -1).cpu())
        out["anomaly"].append(torch.sigmoid(masked_topk_mean(o["seg_anomaly"], mask, cfg["train"]["mil_topk"])).cpu())
        out["seg_anomaly"].append(torch.sigmoid(o["seg_anomaly"]).cpu())
        out["seg_p_violent"].append(1 - torch.softmax(o["seg_logits"], -1)[..., NORMAL_INDEX].cpu())
        out["attention"].append(o["attention"].cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


@torch.no_grad()
def eval_loss(model, x, y, cfg, device, class_w) -> float:
    model.eval()
    xb, yb = x.to(device), y.to(device)
    mask = torch.ones(xb.shape[:2], dtype=torch.bool, device=device)
    return float(compute_loss(model(xb, mask), yb, mask, cfg, class_w))


def nll(y: np.ndarray, probs: np.ndarray) -> float:
    """Mean negative log-likelihood of the true class (no smoothing) -- comparable across configs."""
    return float(-np.log(np.clip(probs[np.arange(len(y)), y], 1e-8, 1)).mean())


def summarize(y: np.ndarray, pred: dict) -> dict:
    m = classification_metrics(y, pred["probs"], CLASS_NAMES, NORMAL_INDEX)
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "binary_auc": m["binary"]["roc_auc"],
            "nll": nll(y, pred["probs"])}


# ---------------------------------------------------------------------------
# One ensemble member
# ---------------------------------------------------------------------------

def train_member(bank, tr_ids, va_ids, cfg: dict, out_dir: Path, device, log, seed: int,
                 teacher: dict = None) -> dict:
    """``teacher``: video -> {"probs", "seg"} soft targets (distill.py); used for training videos only."""
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    t = cfg["train"]

    x_tr, y_tr = bank.x[bank.indices(tr_ids)], bank.labels[bank.indices(tr_ids)]
    if teacher is not None:
        tp_tr = torch.from_numpy(np.stack([teacher[v]["probs"] for v in tr_ids]))
        ts_tr = torch.from_numpy(np.stack([teacher[v]["seg"] for v in tr_ids]))
        if ts_tr.shape[1] != x_tr.shape[1]:
            raise ValueError(f"teacher has {ts_tr.shape[1]} segments, student features {x_tr.shape[1]}")
    x_va, y_va = bank.x[bank.indices(va_ids)], bank.labels[bank.indices(va_ids)]
    feat_std = x_tr.reshape(-1, x_tr.shape[-1]).std(0)

    counts = torch.bincount(y_tr, minlength=len(CLASS_NAMES)).float()
    if t["class_weights"] == "balanced":
        class_w = torch.where(counts > 0, counts.sum() / (len(CLASS_NAMES) * counts.clamp(min=1)),
                              torch.zeros_like(counts))
    else:
        class_w = torch.ones(len(CLASS_NAMES))
    class_w = class_w.to(device)

    layout = [(b, bank.dims[b]) for b in bank.backbones]
    model = build_model(cfg["model"], bank.x.shape[-1], len(CLASS_NAMES), NORMAL_INDEX, layout=layout).to(device)
    n_params = count_parameters(model)
    log(f"  model={cfg['model']['type']} params={n_params:,} | train {len(tr_ids)} val {len(va_ids)} "
        f"| class counts {counts.int().tolist()}")

    no_decay = {id(p) for p in (model.no_decay_parameters() if hasattr(model, "no_decay_parameters") else [])}
    groups = [{"params": [p for p in model.parameters() if id(p) not in no_decay]}]
    if no_decay:
        groups.append({"params": [p for p in model.parameters() if id(p) in no_decay], "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups, lr=t["lr"], weight_decay=t["weight_decay"])
    steps_per_epoch = math.ceil(len(tr_ids) / t["batch_size"])
    total, warm = t["epochs"] * steps_per_epoch, t["warmup_epochs"] * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warm) if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))

    top = []                     # (score, epoch, state) of the best avg_top_k epochs, best first
    best_score, stale, history = None, 0, []
    hist_f = open(out_dir / "history.jsonl", "w", encoding="utf-8")
    for epoch in range(1, t["epochs"] + 1):
        model.train()
        perm = torch.randperm(len(tr_ids), generator=gen)
        run_loss, n_seen = 0.0, 0
        for b in range(0, len(perm), t["batch_size"]):
            bi = perm[b:b + t["batch_size"]]
            tb = None
            if teacher is not None:
                xb, mask, seg_t = augment(x_tr[bi], cfg["augment"], feat_std, t["mil_topk"], gen, aux=ts_tr[bi])
                tb = {"probs": tp_tr[bi].to(device), "seg": seg_t.to(device)}
            else:
                xb, mask = augment(x_tr[bi], cfg["augment"], feat_std, t["mil_topk"], gen)
            xb, mask, yb = xb.to(device), mask.to(device), y_tr[bi].to(device)
            loss = compute_loss(model(xb, mask), yb, mask, cfg, class_w, teacher=tb)
            if hasattr(model, "extra_loss"):            # e.g. L2 pull-back of a text-initialised classifier
                loss = loss + model.extra_loss()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), t["grad_clip"])
            opt.step()
            sched.step()
            run_loss += float(loss) * len(bi)
            n_seen += len(bi)

        tr = summarize(y_tr.numpy(), predict(model, x_tr, cfg, device))
        va = summarize(y_va.numpy(), predict(model, x_va, cfg, device))
        row = {"epoch": epoch, "lr": opt.param_groups[0]["lr"], "train_loss_aug": run_loss / n_seen,
               "train_loss": eval_loss(model, x_tr, y_tr, cfg, device, class_w),
               "val_loss": eval_loss(model, x_va, y_va, cfg, device, class_w),
               **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()}}
        history.append(row)
        hist_f.write(json.dumps(row) + "\n")
        hist_f.flush()

        score = ((va["macro_f1"], -row["val_loss"]) if t["select"] == "macro_f1"
                 else (-row["val_loss"], va["macro_f1"]))
        top.append((score, epoch, copy.deepcopy(model.state_dict())))
        top = sorted(top, key=lambda z: z[0], reverse=True)[: t["avg_top_k"]]
        improved = best_score is None or score > best_score
        if improved:
            best_score, stale = score, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0 or improved:
            log(f"  ep {epoch:3d} loss tr {row['train_loss']:.3f} va {row['val_loss']:.3f} | macro-F1 tr "
                f"{tr['macro_f1']:.3f} va {va['macro_f1']:.3f} | acc va {va['accuracy']:.3f}{'  *' if improved else ''}")
        if stale >= t["patience"]:
            log(f"  early stop at epoch {epoch} (best {top[0][1]})")
            break
    hist_f.close()

    selected = sorted(e for _, e, _ in top)
    if len(top) == 1:
        model.load_state_dict(top[0][2])
    else:
        avg = {k: sum(s[k].float() for _, _, s in top) / len(top) for k in top[0][2]}
        model.load_state_dict(avg)
    tr_final = summarize(y_tr.numpy(), predict(model, x_tr, cfg, device))
    va_pred = predict(model, x_va, cfg, device)
    va_final = summarize(y_va.numpy(), va_pred)
    plot_curves(history, selected, out_dir / "curves.png", " / ".join(out_dir.parts[-3:]))
    torch.save({"state_dict": model.state_dict(), "config": cfg, "class_names": CLASS_NAMES,
                "normal_index": NORMAL_INDEX, "backbones": bank.backbones, "dims": bank.dims,
                "in_dim": int(bank.x.shape[-1]), "num_segments": int(bank.x.shape[1]),
                "feature_contract": bank.models, "selected_epochs": selected, "val_metrics": va_final},
               out_dir / "best.pt")
    return {"model": model, "selected_epochs": selected, "epochs_run": len(history), "params": n_params,
            "train": tr_final, "val": va_final, "val_pred": va_pred}


# ---------------------------------------------------------------------------
# One fold (= one official split, possibly an ensemble of members)
# ---------------------------------------------------------------------------

def train_fold(bank, split: dict, cfg: dict, out_dir: Path, device, log, teacher: dict = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    members = split["members"]
    test_ids = split["test"]
    x_test = bank.x[bank.indices(test_ids)]
    y_test = bank.labels[bank.indices(test_ids)].numpy()

    seg_ks = [int(k) for k in cfg["train"].get("eval_segments") or []]
    member_res, test_preds, test_preds_k = [], [], {k: [] for k in seg_ks}
    oof = {}                                   # val video -> (y, probs)
    for m, (tr_ids, va_ids) in enumerate(members):
        mdir = out_dir if len(members) == 1 else out_dir / f"member{m}"
        if len(members) > 1:
            log(f" member {m + 1}/{len(members)}")
        t_m = teacher[m] if isinstance(teacher, list) else teacher       # member mode: one dict per member
        r = train_member(bank, tr_ids, va_ids, cfg, mdir, device, log, seed=cfg["seed"] + m, teacher=t_m)
        test_preds.append(predict(r["model"], x_test, cfg, device))
        for k in seg_ks:
            test_preds_k[k].append(predict(r["model"], x_test[:, subsample_index(x_test.shape[1], k)], cfg, device))
        y_va = bank.labels[bank.indices(va_ids)].numpy()
        for i, v in enumerate(va_ids):
            oof[v] = (y_va[i], r["val_pred"]["probs"][i])
        member_res.append({k: r[k] for k in ("selected_epochs", "epochs_run", "params", "train", "val")})
        del r

    pred = {k: np.mean([p[k] for p in test_preds], axis=0) for k in test_preds[0]}
    val_ids = sorted(oof)
    val_y = np.array([oof[v][0] for v in val_ids])
    val_p = np.stack([oof[v][1] for v in val_ids])
    val = summarize(val_y, {"probs": val_p})
    train_f1 = float(np.mean([r["train"]["macro_f1"] for r in member_res]))

    test = {"model": classification_metrics(y_test, pred["probs"], CLASS_NAMES, NORMAL_INDEX)}
    test["model"]["binary_topk_anomaly"] = classification_metrics(
        y_test, pred["probs"], CLASS_NAMES, NORMAL_INDEX, binary_score=pred["anomaly"])["binary"]

    xclip_probs = None
    if bank.xclip_logits is not None:
        xl = bank.xclip_logits[bank.indices(test_ids)].numpy()
        if np.isfinite(xl).all():
            xclip_probs = softmax(xl)
            test["xclip_zeroshot"] = classification_metrics(y_test, xclip_probs, CLASS_NAMES, NORMAL_INDEX)
        else:
            log("  WARNING: X-CLIP features missing for some test videos; zero-shot baseline skipped")

    v2_probs = v2_score = None
    if split.get("v2_test_predictions"):
        p2 = split["v2_test_predictions"]
        v2_probs = np.eye(len(CLASS_NAMES))[[CLASS_NAMES.index(p2[v]["pred"]) for v in test_ids]]
        v2_score = np.array([1 - p2[v]["normal_score"] for v in test_ids])
        test["v2"] = classification_metrics(y_test, v2_probs, CLASS_NAMES, NORMAL_INDEX, binary_score=v2_score)
        test["v2"]["note"] = "V2 hard predictions (one-hot); binary ROC-AUC from 1 - V2 normal_score"

    pred_k = {k: {n: np.mean([p[n] for p in ps], axis=0) for n in ps[0]} for k, ps in test_preds_k.items()}
    for k, pk in pred_k.items():
        test[f"model@{k}seg"] = classification_metrics(y_test, pk["probs"], CLASS_NAMES, NORMAL_INDEX)

    if split["protocol"] in ("anomaly", "final"):
        ann = load_temporal_annotations()
        idx = bank.indices(test_ids)
        nf = [bank.meta[i]["num_frames"] for i in idx.tolist()]
        ivs = [ann.get(v, []) for v in test_ids]
        test["model"]["frame_level"] = {
            "mil_anomaly_score": frame_level_auc(pred["seg_anomaly"], nf, ivs),
            "segment_p_violent": frame_level_auc(pred["seg_p_violent"], nf, ivs)}
        for k, pk in pred_k.items():
            test[f"model@{k}seg"]["frame_level"] = {
                "mil_anomaly_score": frame_level_auc(pk["seg_anomaly"], nf, ivs),
                "segment_p_violent": frame_level_auc(pk["seg_p_violent"], nf, ivs)}
        if bank.xclip_logits is not None:
            xdir = bank.features_dir / BACKBONE_DIRS["xclip"]
            seg = [1 - softmax(torch.load(xdir / f"{v}.pt", map_location="cpu", weights_only=True)
                               ["seg_logits"].float().numpy())[:, NORMAL_INDEX] for v in test_ids]
            test["xclip_zeroshot"]["frame_level"] = {"segment_p_violent": frame_level_auc(np.stack(seg), nf, ivs)}

    subsets = {}
    for name, ids in (split.get("test_subsets") or {}).items():
        sel = np.array([test_ids.index(v) for v in ids])
        subsets[name] = {"model": classification_metrics(y_test[sel], pred["probs"][sel], CLASS_NAMES, NORMAL_INDEX)}
        if xclip_probs is not None:
            subsets[name]["xclip_zeroshot"] = classification_metrics(y_test[sel], xclip_probs[sel], CLASS_NAMES,
                                                                     NORMAL_INDEX)
        if v2_probs is not None:
            subsets[name]["v2"] = classification_metrics(y_test[sel], v2_probs[sel], CLASS_NAMES, NORMAL_INDEX,
                                                         binary_score=v2_score[sel])

    result = {"members": member_res, "n_members": len(members), "val": val,
              "val_note": "out-of-fold over all members" if len(members) > 1 else "single hold-out",
              "train_macro_f1_mean_over_members": train_f1, "overfit_gap_macro_f1": train_f1 - val["macro_f1"],
              "best_epoch": [r["selected_epochs"] for r in member_res],
              "test": test, "test_subsets": subsets, "purged": split.get("purged", {})}
    (out_dir / "test_metrics.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    write_predictions(out_dir / "predictions.csv", test_ids, y_test, pred, xclip_probs)
    for k, pk in pred_k.items():
        write_predictions(out_dir / f"predictions_{k}seg.csv", test_ids, y_test, pk, None)
    if len(members) > 1:
        (out_dir / "ensemble.json").write_text(json.dumps(
            {"members": [f"member{m}/best.pt" for m in range(len(members))], "combine": "mean of softmax probs"},
            indent=1), encoding="utf-8")
    return result


def write_predictions(path: Path, ids, y_true, pred: dict, xclip_probs) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video_id", "true", "pred", "confidence", "p_violent", "anomaly_topk", "xclip_pred"]
                   + [f"p_{c}" for c in CLASS_NAMES])
        for i, vid in enumerate(ids):
            p = pred["probs"][i]
            w.writerow([vid, CLASS_NAMES[y_true[i]], CLASS_NAMES[int(p.argmax())], f"{p.max():.4f}",
                        f"{1 - p[NORMAL_INDEX]:.4f}", f"{pred['anomaly'][i]:.4f}",
                        CLASS_NAMES[int(xclip_probs[i].argmax())] if xclip_probs is not None else ""]
                       + [f"{v:.4f}" for v in p])


def plot_curves(history, selected, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(ep, [h["train_loss_aug"] for h in history], label="train (augmented, dropout)", alpha=0.5)
    ax[0].plot(ep, [h["train_loss"] for h in history], label="train")
    ax[0].plot(ep, [h["val_loss"] for h in history], label="val")
    ax[0].set_title("loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [h["train_macro_f1"] for h in history], label="train")
    ax[1].plot(ep, [h["val_macro_f1"] for h in history], label="val")
    ax[1].set_title("macro-F1 (14 classes)"); ax[1].set_xlabel("epoch"); ax[1].set_ylim(0, 1)
    for a in ax:
        for i, e in enumerate(selected):
            a.axvline(e, color="grey", ls="--", lw=1, label=f"selected {selected}" if i == 0 else None)
        a.legend(fontsize=8); a.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Cross-fold summary
# ---------------------------------------------------------------------------

def mean_std(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1)) if len(v) > 1 else 0.0, "n": len(v)}


def _frame_auc(m: dict, kind: str = None):
    fl = m.get("frame_level") or {}
    if kind is None:                       # the system's own anomaly score: MIL head, else segment P(violent)
        kind = "mil_anomaly_score" if "mil_anomaly_score" in fl else "segment_p_violent"
    return (fl.get(kind) or {}).get("frame_auc")


METRICS = {"accuracy": lambda m: m["accuracy"], "macro_f1": lambda m: m["macro_f1"],
           "binary_accuracy": lambda m: m["binary"]["accuracy"], "binary_auc": lambda m: m["binary"]["roc_auc"],
           "frame_auc": _frame_auc,
           "frame_auc_segment_p_violent": lambda m: _frame_auc(m, "segment_p_violent")}


def _systems(per_fold_tests) -> list:
    """Fixed systems first, then extra ones such as model@16seg, in first-seen order."""
    extra = [k for t in per_fold_tests for k in t if k not in SYSTEMS]
    return list(SYSTEMS) + list(dict.fromkeys(extra))


def _system_table(per_fold_tests) -> dict:
    out = {}
    for sysname in _systems(per_fold_tests):
        rows = [t[sysname] for t in per_fold_tests if sysname in t]
        if rows:
            out[sysname] = {k: mean_std([g(r) for r in rows]) for k, g in METRICS.items()}
    return out


def summarize_folds(results: dict, cfg: dict, exp_dir: Path) -> dict:
    tests = [r["test"] for r in results.values()]
    subsets = sorted({s for r in results.values() for s in r["test_subsets"]})
    per_class = {c: mean_std([t["model"]["per_class"][c]["f1"] for t in tests]) for c in CLASS_NAMES}
    cm = np.sum([np.array(t["model"]["confusion_matrix"]) for t in tests], axis=0)
    summary = {
        "protocol": cfg["split"]["protocol"], "folds": [str(k) for k in results],
        "std_note": "sample std (ddof=1) over folds",
        "test": _system_table(tests),
        "test_subsets": {s: _system_table([r["test_subsets"][s] for r in results.values() if s in r["test_subsets"]])
                         for s in subsets},
        "val": {k: mean_std([r["val"][k] for r in results.values()]) for k in ("macro_f1", "accuracy", "nll")},
        "overfit_gap_macro_f1": mean_std([r["overfit_gap_macro_f1"] for r in results.values()]),
        "selected_epochs": {str(k): r["best_epoch"] for k, r in results.items()},
        "per_class_f1": per_class,
        "confusion_matrix_pooled": cm.tolist(),
        "purged": {str(k): r["purged"] for k, r in results.items()},
    }
    (exp_dir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    plot_confusion(cm, exp_dir / "confusion_matrix.png", f"{exp_dir.name}: test, pooled over folds")

    def fmt(ms):
        return "–" if ms is None else (f"{ms['mean']:.3f} ± {ms['std']:.3f}" if ms["n"] > 1 else f"{ms['mean']:.3f}")

    def table(tab):
        systems = list(tab)
        lines = ["| metric | " + " | ".join(systems) + " |", "|---" * (len(systems) + 1) + "|"]
        for k in METRICS:
            vals = [tab[s][k] for s in systems]
            if any(v is not None for v in vals):
                lines.append(f"| {k} | " + " | ".join(fmt(v) for v in vals) + " |")
        return lines

    t = cfg["train"]
    lines = [f"# {exp_dir.name}", "",
             f"Protocol `{summary['protocol']}`, folds {summary['folds']}, backbones {cfg['backbones']}, model "
             f"`{cfg['model']['type']}` (hidden {cfg['model'].get('hidden')}, input dropout "
             f"{cfg['model'].get('input_dropout')}), select `{t['select']}`, avg_top_k {t['avg_top_k']}, "
             f"ensemble_k {t['ensemble_k']}. Test sets scored once with the selected weights. "
             f"{summary['std_note']}.", "", "## Test", ""] + table(summary["test"])
    for s in subsets:
        lines += ["", f"## Test subset `{s}`", ""] + table(summary["test_subsets"][s])
    lines += ["", "## Validation (used for all selection)", "",
              f"macro-F1 {fmt(summary['val']['macro_f1'])}, accuracy {fmt(summary['val']['accuracy'])}, "
              f"NLL {fmt(summary['val']['nll'])}; train−val macro-F1 gap {fmt(summary['overfit_gap_macro_f1'])}; "
              f"selected epochs {summary['selected_epochs']}.", "",
              "## Per-class test F1 (model)", "", "| class | F1 |", "|---|---|"]
    lines += [f"| {c} | {fmt(per_class[c])} |" for c in CLASS_NAMES]
    lines += ["", "Confusion matrix (rows = true, columns = predicted), pooled over folds: `confusion_matrix.png`."]
    (exp_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def plot_confusion(cm: np.ndarray, path: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = cm.sum(1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros_like(cm, dtype=float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(CLASS_NAMES)), CLASS_NAMES, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{title}\n(colour = row-normalised recall, numbers = video counts)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------

def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--features-dir", default=str(V3_DIR / "features"))
    ap.add_argument("--runs-dir", default=str(V3_DIR / "runs"))
    ap.add_argument("--exp-name", default=None, help="default: config file stem (+ _<protocol> if not ar)")
    ap.add_argument("--protocol", choices=["ar", "anomaly", "final", "v2"], default=None)
    ap.add_argument("--folds", default=None, help="e.g. 1,2,3,4 (ar protocol)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--ensemble-k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):          # Windows consoles / redirected logs default to cp1252
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = resolve_config(args)
    name = args.exp_name or (Path(args.config).stem if args.config else "default")
    if args.exp_name is None and cfg["split"]["protocol"] != "ar":
        name += f"_{cfg['split']['protocol']}"
    exp_dir = Path(args.runs_dir) / name
    if exp_dir.exists() and any(exp_dir.iterdir()):
        raise SystemExit(f"{exp_dir} already exists; choose another --exp-name (run folders are never overwritten)")
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    log_f = open(exp_dir / "train.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    log(f"Experiment {name} on {device} | config {json.dumps(cfg)}")
    bank = load_feature_bank(Path(args.features_dir), cfg["backbones"], log=log)

    results = {}
    for fold in cfg["split"]["folds"]:
        split = make_split(bank, cfg["split"]["protocol"], fold or None, cfg["split"]["val_frac"], cfg["seed"],
                           ensemble_k=cfg["train"]["ensemble_k"])
        key = f"fold{fold}" if fold else cfg["split"]["protocol"]
        fold_dir = exp_dir / key
        fold_dir.mkdir(parents=True, exist_ok=True)
        (fold_dir / "split.json").write_text(json.dumps({k: v for k, v in split.items()
                                                         if k != "v2_test_predictions"}, indent=1), encoding="utf-8")
        log(f"{key}: train {len(split['train'])} val {len(split['val'])} test {len(split['test'])} | missing "
            f"features train {split['missing']['train']} test {split['missing']['test']} | purged "
            f"{ {k: len(v) for k, v in split['purged'].items()} }")
        teacher = None
        d = cfg["train"].get("distill")
        if d:
            from training.v3.head import distill
            tdir = Path(args.runs_dir) / d["teacher"] / key
            mode = d.get("mode", "member")
            if mode == "member":
                teacher = distill.member_targets(tdir, Path(args.features_dir), split["members"], split["test"],
                                                 device, log)
            elif mode == "oof":
                pool = sorted({v for tr, _ in split["members"] for v in tr})
                teacher = distill.teacher_targets(tdir, Path(args.features_dir), pool, split["test"], device, log)
            else:
                raise ValueError(f"train.distill.mode must be 'member' or 'oof', not {mode!r}")
        r = train_fold(bank, split, cfg, fold_dir, device, log, teacher=teacher)
        m, xc = r["test"]["model"], r["test"].get("xclip_zeroshot")
        extra = f" | V2 acc {r['test']['v2']['accuracy']:.3f}" if "v2" in r["test"] else ""
        log(f"{key} TEST: acc {m['accuracy']:.3f} macro-F1 {m['macro_f1']:.3f} bin-AUC {m['binary']['roc_auc']} "
            f"| X-CLIP acc {xc['accuracy'] if xc else 'n/a'}{extra} | val macro-F1 {r['val']['macro_f1']:.3f} "
            f"| gap {r['overfit_gap_macro_f1']:.3f}")
        results[key] = r

    summary = summarize_folds(results, cfg, exp_dir)
    log((exp_dir / "summary.md").read_text(encoding="utf-8"))
    log_f.close()
    return summary


if __name__ == "__main__":
    main()
