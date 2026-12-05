"""
text_prompts.py
===============
Phase 4.1: SigLIP text embeddings for the 14 classes, and the SigLIP zero-shot baseline.

1. ``encode``: encode a fixed prompt set with the SigLIP text tower (pinned revision) and save
   ``training/v3/head/text_embeddings/<feature dir>.pt``::

       text_emb     [14, D] L2-normalised, mean over prompts (CLASS_NAMES order)
       single_emb   [14, D] L2-normalised, one prompt per class (the X-CLIP prompt)
       logit_scale, logit_bias   SigLIP's own (log-)scale and bias
       prompts, model_id, model_revision

   The text-initialised heads (``model.TextInitLinear`` / ``TextInitMIL``) start from ``text_emb``.

2. ``zeroshot``: score SigLIP zero-shot on the official test sets with the cached segment
   features (no training): AR folds 1-4 (168 videos each) and Anomaly_Test (290). Video
   embedding = mean of L2-normalised segment embeddings. Written like a training run
   (``runs/<name>/<fold>/test_metrics.json``, ``predictions.csv``, ``summary.md``) so
   ``report.py`` reads it the same way.

The prompt set is fixed in this file before any scoring; it is not tuned on any test set.
The ensemble (``text_emb``) is the primary variant; the single prompt is reported for reference.

Usage (from backend/, venv-v3)::

    venv-v3\\Scripts\\python -m training.v3.head.text_prompts encode --backbone siglip
    venv-v3\\Scripts\\python -m training.v3.head.text_prompts zeroshot --backbone siglip
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from training.v3.common.env import V3_DIR, setup_env  # noqa: E402

setup_env()

import numpy as np  # noqa: E402
import torch  # noqa: E402

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.extract.backbones import CLASS_PROMPTS, MODELS  # noqa: E402

TEXT_DIR = Path(__file__).resolve().parent / "text_embeddings"

TEMPLATES = ["cctv footage of {}.", "a surveillance camera image of {}.", "a photo of {}."]

DESCRIPTIONS: Dict[str, List[str]] = {
    "Abuse": ["a person abusing a child", "a person hitting an elderly person", "a person mistreating an animal"],
    "Arrest": ["police officers arresting a person", "police handcuffing a man", "a police arrest"],
    "Arson": ["a person setting fire to a building", "a person setting a car on fire",
              "arson, a fire started on purpose"],
    "Assault": ["a person attacking and beating another person", "a man punching a defenceless person",
                "a violent assault on the street"],
    "Burglary": ["a burglar breaking into a house", "a person breaking into a shop at night", "a burglary"],
    "Explosion": ["an explosion", "a big explosion with fire and smoke", "a blast destroying a building"],
    "Fighting": ["people fighting each other", "a fight between two men", "a group of people brawling"],
    "NormalVideos": ["people doing normal everyday activities", "an ordinary scene with nothing unusual happening",
                     "people walking normally"],
    "RoadAccidents": ["a car crash on the road", "a vehicle hitting a pedestrian", "a traffic accident"],
    "Robbery": ["an armed robbery of a store", "a robber threatening a cashier with a gun",
                "a person being robbed on the street"],
    "Shooting": ["a person shooting a gun", "a gunman firing a weapon", "a shooting"],
    "Shoplifting": ["a person shoplifting items in a store", "a customer hiding merchandise in their clothes",
                    "shoplifting"],
    "Stealing": ["a person stealing a car", "a thief stealing someone's belongings", "a person stealing a motorcycle"],
    "Vandalism": ["a person vandalizing property", "a person smashing windows", "a person damaging a car"],
}


def prompts_for(cls: str) -> List[str]:
    return [t.format(d) for d in DESCRIPTIONS[cls] for t in TEMPLATES]


def text_path(feature_dir_name: str) -> Path:
    return TEXT_DIR / f"{feature_dir_name}.pt"


def load_text_embeddings(feature_dir_name: str) -> dict:
    p = text_path(feature_dir_name)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing; run: python -m training.v3.head.text_prompts encode")
    return torch.load(p, map_location="cpu", weights_only=True)


@torch.no_grad()
def encode(backbone: str, device: str) -> Path:
    from transformers import AutoModel, AutoTokenizer
    cfg = MODELS[backbone]
    model = AutoModel.from_pretrained(cfg["id"], revision=cfg["revision"]).to(device).eval()
    tok = AutoTokenizer.from_pretrained(cfg["id"], revision=cfg["revision"])

    def embed(texts: List[str]) -> torch.Tensor:
        # SigLIP was trained on lower-cased text padded to 64 tokens; match that exactly.
        enc = tok([t.lower() for t in texts], padding="max_length", max_length=64, truncation=True,
                  return_tensors="pt").to(device)
        e = model.get_text_features(**enc).float()
        return torch.nn.functional.normalize(e, dim=-1).cpu()

    ens, single, prompts = [], [], {}
    for c in CLASS_NAMES:
        p = prompts_for(c)
        prompts[c] = p
        ens.append(torch.nn.functional.normalize(embed(p).mean(0), dim=-1))
        single.append(embed([CLASS_PROMPTS[c]])[0])
    out = {"text_emb": torch.stack(ens), "single_emb": torch.stack(single),
           "logit_scale": float(model.logit_scale.item()), "logit_bias": float(model.logit_bias.item()),
           "class_names": list(CLASS_NAMES), "model_id": cfg["id"], "model_revision": cfg["revision"],
           "templates": TEMPLATES, "prompts_json": json.dumps(prompts)}
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    path = text_path(cfg["dir"])
    torch.save(out, path)
    sims = out["text_emb"] @ out["text_emb"].T
    off = sims[~torch.eye(len(CLASS_NAMES), dtype=torch.bool)]
    print(f"Saved {path}: text_emb {tuple(out['text_emb'].shape)}, logit_scale exp "
          f"{np.exp(out['logit_scale']):.1f}, bias {out['logit_bias']:.2f}; class-text cosine off-diagonal "
          f"mean {off.mean():.3f} max {off.max():.3f}")
    return path


def zeroshot(backbone: str, name: str) -> None:
    from training.v3.head.features import NORMAL_INDEX, load_feature_bank
    from training.v3.head.metrics import classification_metrics, frame_level_auc
    from training.v3.head.splits import make_split
    from training.v3.head.train_head import summarize_folds, write_predictions
    from training.v3.data.ucf_splits import load_temporal_annotations

    cfg_m = MODELS[backbone]
    te = load_text_embeddings(cfg_m["dir"])
    exp_dir = V3_DIR / "runs" / name
    if exp_dir.exists() and any(exp_dir.iterdir()):
        raise SystemExit(f"{exp_dir} already exists")
    exp_dir.mkdir(parents=True)
    bank = load_feature_bank(V3_DIR / "features", [backbone],
                             with_xclip=True)
    if bank.models[bank.backbones[0]]["model_revision"] != te["model_revision"]:
        raise ValueError("Image features and text embeddings come from different model revisions")
    seg = torch.nn.functional.normalize(bank.x, dim=-1)                          # [N, T, D]
    vid = torch.nn.functional.normalize(seg.mean(1), dim=-1)                     # [N, D]
    scale = float(np.exp(te["logit_scale"]))

    results, lines = {}, []
    for variant, W in (("ensemble", te["text_emb"]), ("single_prompt", te["single_emb"])):
        v_logits = (scale * vid @ W.T).numpy()
        s_logits = scale * seg @ W.T                                             # [N, T, C]
        seg_p_violent = (1 - torch.softmax(s_logits, -1)[..., NORMAL_INDEX]).numpy()
        probs_all = torch.softmax(torch.from_numpy(v_logits), -1).numpy()
        per = {}
        for proto, folds in (("ar", [1, 2, 3, 4]), ("anomaly", [None])):
            for fold in folds:
                split = make_split(bank, proto, fold)
                idx = bank.indices(split["test"]).numpy()
                y = bank.labels[idx].numpy()
                m = classification_metrics(y, probs_all[idx], CLASS_NAMES, NORMAL_INDEX)
                if proto == "anomaly":
                    ann = load_temporal_annotations()
                    nf = [bank.meta[i]["num_frames"] for i in idx]
                    m["frame_level"] = {"segment_p_violent": frame_level_auc(
                        seg_p_violent[idx], nf, [ann.get(v, []) for v in split["test"]])}
                key = f"fold{fold}" if fold else "anomaly"
                per[key] = m
                if variant == "ensemble":
                    d = exp_dir / key
                    d.mkdir()
                    (d / "test_metrics.json").write_text(json.dumps({"test": {"model": m}}, indent=1),
                                                         encoding="utf-8")
                    pred = {"probs": probs_all[idx], "anomaly": 1 - probs_all[idx][:, NORMAL_INDEX]}
                    write_predictions(d / "predictions.csv", split["test"], y, pred, None)
        results[variant] = per
        ar = [per[f"fold{k}"] for k in (1, 2, 3, 4)]
        an = per["anomaly"]
        lines.append(f"| {variant} | {np.mean([m['accuracy'] for m in ar]):.3f} ± {np.std([m['accuracy'] for m in ar], ddof=1):.3f} "
                     f"| {np.mean([m['macro_f1'] for m in ar]):.3f} ± {np.std([m['macro_f1'] for m in ar], ddof=1):.3f} "
                     f"| {np.mean([m['binary']['roc_auc'] for m in ar]):.3f} | {an['accuracy']:.3f} | {an['macro_f1']:.3f} "
                     f"| {an['binary']['roc_auc']:.3f} | {an['frame_level']['segment_p_violent']['frame_auc']:.3f} |")

    (exp_dir / "zeroshot.json").write_text(json.dumps(
        {"backbone": backbone, "model_id": te["model_id"], "model_revision": te["model_revision"],
         "logit_scale_exp": scale, "results": results}, indent=1), encoding="utf-8")
    md = [f"# {name}: SigLIP zero-shot ({te['model_id']})", "",
          "No training. Video embedding = mean of L2-normalised segment embeddings; logits = scale x cosine "
          "with the class text embeddings. Prompt set fixed in `head/text_prompts.py` before scoring; "
          "`ensemble` (3 descriptions x 3 templates per class) is the primary variant.", "",
          "| prompts | AR acc | AR macro-F1 | AR binary AUC | Anomaly_Test acc | Anomaly_Test macro-F1 | "
          "Anomaly_Test binary AUC | Anomaly_Test frame AUC |", "|---|---|---|---|---|---|---|---|"] + lines
    (exp_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["encode", "zeroshot"])
    ap.add_argument("--backbone", default="siglip", choices=["siglip", "siglip_so400m"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    if a.action == "encode":
        encode(a.backbone, a.device)
    else:
        zeroshot(a.backbone, a.name or f"zs_{MODELS[a.backbone]['dir']}")


if __name__ == "__main__":
    main()
