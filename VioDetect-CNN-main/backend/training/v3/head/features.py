"""
features.py
===========
Loads the cached Phase 2 features (``backend/training/v3/features/``) into memory.

Layout written by ``extract/extract_features.py``::

    features/videomae_base_k400/<video_id>.pt   emb [32, 768]
    features/siglip2_base_224/<video_id>.pt     emb [32, 768]
    features/xclip_b32_zeroshot/<video_id>.pt   seg_logits [32, 14], video_logits [14]

The whole corpus (~2,000 videos x 32 segments x 1,536 dims) is ~400 MB in float32,
so everything is held in one tensor and batches are sliced from it.
"""

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from utils.constants import CLASS_NAMES  # noqa: E402

BACKBONE_DIRS = {"videomae": "videomae_base_k400", "siglip": "siglip2_base_224", "siglip_so400m": "siglip2_so400m_384",
                 "siglip_person": "siglip2_base_224_person",          # Phase 5 (b): SigLIP2-B on person crops
                 "xclip": "xclip_b32_zeroshot"}
NORMAL_CLASS = "NormalVideos"
NORMAL_INDEX = CLASS_NAMES.index(NORMAL_CLASS)
META_KEYS = ("collection", "num_frames", "fps", "stride", "decode_backend", "extractor_version", "model_id",
             "model_revision")


@dataclass
class FeatureBank:
    video_ids: List[str]
    x: torch.Tensor                       # [N, T, D] float32, backbones concatenated in `backbones` order
    labels: torch.Tensor                  # [N] long, index into CLASS_NAMES
    meta: List[dict]                      # per video: collection, num_frames, fps, segment_bounds, ...
    backbones: List[str]
    dims: Dict[str, int]
    models: Dict[str, dict]               # backbone -> model_id, model_revision, extractor_version
    xclip_logits: Optional[torch.Tensor]  # [N, C] mean of X-CLIP segment logits (zero-shot), NaN rows if absent
    features_dir: Optional[Path] = None

    def __post_init__(self) -> None:
        self._pos = {v: i for i, v in enumerate(self.video_ids)}

    def __len__(self) -> int:
        return len(self.video_ids)

    def indices(self, ids: Sequence[str]) -> torch.Tensor:
        return torch.tensor([self._pos[v] for v in ids], dtype=torch.long)

    def has(self, video_id: str) -> bool:
        return video_id in self._pos


def _load(path: Path) -> dict:
    # weights_only: the archives come from Kaggle, never unpickle arbitrary objects.
    return torch.load(path, map_location="cpu", weights_only=True)


def load_feature_bank(features_dir: Path, backbones: Sequence[str], with_xclip: bool = True,
                      log=print) -> FeatureBank:
    features_dir = Path(features_dir)
    backbones = list(backbones)
    unknown = [b for b in backbones if b not in BACKBONE_DIRS or b == "xclip"]
    if unknown:
        raise ValueError(f"Unknown embedding backbone(s): {unknown}; choose from videomae, siglip")

    stems = []
    for b in backbones:
        d = features_dir / BACKBONE_DIRS[b]
        if not d.is_dir():
            raise FileNotFoundError(f"Feature folder missing: {d}")
        stems.append({p.stem for p in d.glob("*.pt")})
    ids = sorted(set.intersection(*stems))
    partial = sorted(set.union(*stems) - set(ids))
    if partial:
        log(f"WARNING: {len(partial)} videos lack some backbone features and are skipped, e.g. {partial[:5]}")
    if not ids:
        raise RuntimeError(f"No videos with features for {backbones} under {features_dir}")

    xs, labels, metas, xclip = [], [], [], []
    dims: Dict[str, int] = {}
    models: Dict[str, dict] = {}
    xclip_dir = features_dir / BACKBONE_DIRS["xclip"]
    for vid in ids:
        parts, meta = [], None
        for b in backbones:
            d = _load(features_dir / BACKBONE_DIRS[b] / f"{vid}.pt")
            emb = d["emb"].float()
            if not torch.isfinite(emb).all():
                raise ValueError(f"Non-finite features in {b}/{vid}.pt")
            dims[b] = emb.shape[-1]
            contract = {k: d.get(k) for k in ("model_id", "model_revision", "extractor_version")}
            if models.setdefault(b, contract) != contract:
                raise ValueError(f"{b}/{vid}.pt was extracted with {contract}, others with {models[b]}")
            parts.append(emb)
            if meta is None:
                meta = {k: d.get(k) for k in META_KEYS}
                meta["class_name"] = d["class_name"]
                meta["segment_bounds"] = d["segment_bounds"].long()
            elif d["class_name"] != meta["class_name"]:
                raise ValueError(f"Class mismatch between backbones for {vid}")
        if meta["class_name"] not in CLASS_NAMES:
            raise ValueError(f"Unknown class {meta['class_name']!r} in {vid}")
        xs.append(torch.cat(parts, dim=-1))
        labels.append(CLASS_NAMES.index(meta["class_name"]))
        metas.append(meta)
        if with_xclip:
            p = xclip_dir / f"{vid}.pt"
            xclip.append(_load(p)["seg_logits"].float().mean(0) if p.exists()
                         else torch.full((len(CLASS_NAMES),), float("nan")))

    lengths = {x.shape[0] for x in xs}
    if len(lengths) != 1:
        raise ValueError(f"Videos have different segment counts: {sorted(lengths)}")
    bank = FeatureBank(video_ids=ids, x=torch.stack(xs), labels=torch.tensor(labels), meta=metas,
                       backbones=backbones, dims=dims, models=models,
                       xclip_logits=torch.stack(xclip) if with_xclip else None, features_dir=features_dir)
    log(f"Loaded features: {len(ids)} videos, x {tuple(bank.x.shape)} ({'+'.join(backbones)})")
    return bank
