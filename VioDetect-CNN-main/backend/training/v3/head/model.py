"""
model.py
========
Small, heavily regularised heads on top of frozen segment features [B, T, D].

* ``TemporalMILHead`` (default)
    LayerNorm -> dropout -> Linear(D, H) -> GELU, then one residual temporal Conv1d
    (kernel 3 = neighbouring ~2 s clips), then
      - attention-MIL pooling -> shared classifier  -> video class logits [B, C]
      - the same classifier on every segment        -> segment class logits [B, T, C]
      - a per-segment anomaly logit                 -> [B, T] (top-k MIL, frame-level AUC)
* ``LinearProbe``: mean-pool -> LayerNorm -> dropout -> Linear. The overfitting yardstick:
  the MIL head has to beat it to justify its extra parameters.

Both accept a boolean ``mask`` [B, T] (False = missing segment), so the same weights
serve short webcam bursts with fewer than 32 segments.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

NEG = -1e4


def _full_mask(x: torch.Tensor) -> torch.Tensor:
    return torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)


def masked_topk_mean(scores: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
    """Mean of the k highest valid scores per row ([B, T] -> [B]); uses all valid ones if fewer."""
    k = max(1, min(k, scores.shape[1]))
    top = scores.masked_fill(~mask, NEG).topk(k, dim=1).values            # [B, k]
    valid = torch.arange(k, device=scores.device)[None, :] < mask.sum(1, keepdim=True).clamp(min=1)
    return (top * valid).sum(1) / valid.sum(1)


class TemporalMILHead(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, hidden: int = 128, attn_hidden: int = 64,
                 temporal_kernel: int = 3, dropout: float = 0.5, input_dropout: float = 0.2) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(input_dropout)
        self.proj = nn.Linear(in_dim, hidden)
        self.temporal = nn.Conv1d(hidden, hidden, temporal_kernel, padding=temporal_kernel // 2)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Sequential(nn.Linear(hidden, attn_hidden), nn.Tanh(), nn.Linear(attn_hidden, 1))
        self.classifier = nn.Linear(hidden, num_classes)
        self.anomaly = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mask = _full_mask(x) if mask is None else mask
        m = mask.unsqueeze(-1).float()
        h = self.drop(F.gelu(self.proj(self.in_drop(self.norm(x))))) * m               # [B, T, H]
        t = self.temporal(h.transpose(1, 2)).transpose(1, 2)
        h = (h + self.drop(F.gelu(t))) * m
        a = self.attn(h).squeeze(-1).masked_fill(~mask, NEG)                           # [B, T]
        w = torch.softmax(a, dim=1)
        pooled = torch.einsum("bt,bth->bh", w, h)
        return {"video_logits": self.classifier(pooled), "seg_logits": self.classifier(h),
                "seg_anomaly": self.anomaly(h).squeeze(-1), "attention": w, "pooled": pooled}


class LinearProbe(nn.Module):
    def __init__(self, in_dim: int, num_classes: int, normal_index: int, dropout: float = 0.5, **_) -> None:
        super().__init__()
        self.normal_index = normal_index
        self.norm = nn.LayerNorm(in_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(in_dim, num_classes)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mask = _full_mask(x) if mask is None else mask
        m = mask.unsqueeze(-1).float()
        pooled = (x * m).sum(1) / m.sum(1).clamp(min=1)
        seg_logits = self.classifier(self.norm(x))
        # No separate anomaly unit: segment anomaly logit = log-odds of "not Normal".
        others = torch.cat([seg_logits[..., :self.normal_index], seg_logits[..., self.normal_index + 1:]], -1)
        seg_anomaly = others.logsumexp(-1) - seg_logits[..., self.normal_index]
        pooled = self.norm(pooled)
        return {"video_logits": self.classifier(self.drop(pooled)), "seg_logits": seg_logits,
                "seg_anomaly": seg_anomaly, "attention": m.squeeze(-1) / m.sum(1).clamp(min=1), "pooled": pooled}


# ---------------------------------------------------------------------------
# Phase 4.1: classifiers in SigLIP's image-text space, initialised from class text embeddings
# ---------------------------------------------------------------------------

def _not_normal_log_odds(seg_logits: torch.Tensor, normal_index: int) -> torch.Tensor:
    others = torch.cat([seg_logits[..., :normal_index], seg_logits[..., normal_index + 1:]], -1)
    return others.logsumexp(-1) - seg_logits[..., normal_index]


class TextClassifier(nn.Module):
    """
    Cosine classifier ``logits = exp(log_scale) * <z, normalize(W0 + delta)> + bias`` on
    L2-normalised SigLIP embeddings z. ``W0`` (buffer) = class text embeddings (``init='text'``)
    or random unit vectors (``init='random'``, ablation). ``delta`` starts at zero and is pulled
    back towards zero by ``pullback * ||delta||^2`` (L2-SP), so the classifier stays close to
    the text prior unless the training data clearly disagree. At step 0 the head reproduces
    SigLIP zero-shot.
    """

    def __init__(self, text_emb: torch.Tensor, log_scale: float, init: str = "text") -> None:
        super().__init__()
        if init == "random":
            g = torch.Generator().manual_seed(0)
            w0 = torch.randn(text_emb.shape, generator=g)
        elif init == "text":
            w0 = text_emb.float().clone()
        else:
            raise ValueError("init must be 'text' or 'random'")
        self.register_buffer("w0", F.normalize(w0, dim=-1))
        self.delta = nn.Parameter(torch.zeros_like(self.w0))
        self.log_scale = nn.Parameter(torch.tensor(float(log_scale)))
        self.bias = nn.Parameter(torch.zeros(text_emb.shape[0]))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        w = F.normalize(self.w0 + self.delta, dim=-1)
        return self.log_scale.exp() * z @ w.T + self.bias

    def pullback(self) -> torch.Tensor:
        return (self.delta ** 2).sum()


class _TextHeadBase(nn.Module):
    """Shared plumbing: which slice of the concatenated input is the SigLIP embedding."""

    def __init__(self, in_dim: int, layout, text: dict, text_backbone: str, init: str, pullback: float) -> None:
        super().__init__()
        offset, found = 0, None
        for name, dim in layout:
            if name == text_backbone:
                found = (offset, dim)
            offset += dim
        if found is None or offset != in_dim:
            raise ValueError(f"text_backbone {text_backbone!r} not in feature layout {layout}")
        if text["text_emb"].shape[1] != found[1]:
            raise ValueError(f"text embedding dim {text['text_emb'].shape[1]} != {text_backbone} dim {found[1]}")
        self.sl = slice(found[0], found[0] + found[1])
        self.cls = TextClassifier(text["text_emb"], text["logit_scale"], init)
        self.pullback_weight = float(pullback)

    def extra_loss(self) -> torch.Tensor:
        return self.pullback_weight * self.cls.pullback()

    def no_decay_parameters(self):
        """The text classifier is regularised by the pull-back, not by weight decay towards 0."""
        return list(self.cls.parameters())

    def siglip(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x[..., self.sl], dim=-1)


class TextInitLinear(_TextHeadBase):
    """Mean of L2-normalised SigLIP segment embeddings -> text-initialised cosine classifier."""

    def __init__(self, in_dim: int, num_classes: int, normal_index: int, layout, text: dict,
                 text_backbone: str = "siglip", init: str = "text", pullback: float = 10.0,
                 dropout: float = 0.5, **_) -> None:
        super().__init__(in_dim, layout, text, text_backbone, init, pullback)
        self.normal_index = normal_index
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mask = _full_mask(x) if mask is None else mask
        m = mask.unsqueeze(-1).float()
        z = self.siglip(x)
        pooled = F.normalize(self.drop((z * m).sum(1) / m.sum(1).clamp(min=1)), dim=-1)
        seg_logits = self.cls(z)
        return {"video_logits": self.cls(pooled), "seg_logits": seg_logits,
                "seg_anomaly": _not_normal_log_odds(seg_logits, self.normal_index),
                "attention": m.squeeze(-1) / m.sum(1).clamp(min=1), "pooled": pooled}


class TextInitMIL(_TextHeadBase):
    """
    Attention-MIL head whose class decision lives in SigLIP space.

    Trunk (as ``TemporalMILHead``, on *all* input features, e.g. SigLIP + VideoMAE):
    LayerNorm -> Linear(D, H) -> GELU -> residual temporal Conv1d -> h_t. From h_t come the
    attention weights and the per-segment anomaly logit (MIL timeline). The class evidence of
    segment t is ``e_t = z_t + U h_t``, where z_t is the normalised SigLIP embedding and U is
    zero-initialised, so the head starts as attention-weighted SigLIP zero-shot and learns a
    correction (including motion context from VideoMAE when present).
    """

    def __init__(self, in_dim: int, num_classes: int, normal_index: int, layout, text: dict,
                 text_backbone: str = "siglip", init: str = "text", pullback: float = 10.0,
                 hidden: int = 128, attn_hidden: int = 64, temporal_kernel: int = 3, dropout: float = 0.5,
                 input_dropout: float = 0.2, **_) -> None:
        super().__init__(in_dim, layout, text, text_backbone, init, pullback)
        self.normal_index = normal_index
        self.norm = nn.LayerNorm(in_dim)
        self.in_drop = nn.Dropout(input_dropout)
        self.proj = nn.Linear(in_dim, hidden)
        self.temporal = nn.Conv1d(hidden, hidden, temporal_kernel, padding=temporal_kernel // 2)
        self.drop = nn.Dropout(dropout)
        self.attn = nn.Sequential(nn.Linear(hidden, attn_hidden), nn.Tanh(), nn.Linear(attn_hidden, 1))
        self.anomaly = nn.Linear(hidden, 1)
        self.up = nn.Linear(hidden, self.sl.stop - self.sl.start)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.z_drop = nn.Dropout(input_dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        mask = _full_mask(x) if mask is None else mask
        m = mask.unsqueeze(-1).float()
        h = self.drop(F.gelu(self.proj(self.in_drop(self.norm(x))))) * m
        t = self.temporal(h.transpose(1, 2)).transpose(1, 2)
        h = (h + self.drop(F.gelu(t))) * m
        a = self.attn(h).squeeze(-1).masked_fill(~mask, NEG)
        w = torch.softmax(a, dim=1)
        e = F.normalize(self.z_drop(self.siglip(x)), dim=-1) + self.up(h)         # [B, T, D]
        pooled = F.normalize(torch.einsum("bt,btd->bd", w, e), dim=-1)
        seg_logits = self.cls(F.normalize(e, dim=-1))
        return {"video_logits": self.cls(pooled), "seg_logits": seg_logits,
                "seg_anomaly": self.anomaly(h).squeeze(-1), "attention": w, "pooled": pooled}


MODELS = {"mil": TemporalMILHead, "linear": LinearProbe, "text_linear": TextInitLinear, "text_mil": TextInitMIL}
TEXT_MODELS = ("text_linear", "text_mil")


def build_model(model_cfg: dict, in_dim: int, num_classes: int, normal_index: int, layout=None,
                text: Optional[dict] = None) -> nn.Module:
    """``layout``: [(backbone, dim), ...] in input order; needed by the text-initialised heads.
    ``text``: text embeddings for the text heads; default = the cached file under head/text_embeddings
    (the app passes the copy stored in its model bundle).
    ``hier: true`` wraps the head in a group -> class head (hier.py, Phase 5 d)."""
    cfg = dict(model_cfg)
    kind = cfg.pop("type")
    hier = cfg.pop("hier", False)
    group_dropout = cfg.pop("group_dropout", 0.0)
    if kind == "linear":
        cfg["normal_index"] = normal_index
    if kind in TEXT_MODELS:
        from training.v3.head.features import BACKBONE_DIRS
        from training.v3.head.text_prompts import load_text_embeddings
        if layout is None:
            raise ValueError(f"model type {kind} needs the feature layout")
        if text is None:
            tb = cfg.get("text_backbone", "siglip")
            # Person crops (Phase 5 b) are encoded by the same SigLIP2-B model, so they share its text embeddings.
            text = load_text_embeddings(BACKBONE_DIRS["siglip" if tb == "siglip_person" else tb])
        cfg.update(normal_index=normal_index, layout=layout, text=text)
    model = MODELS[kind](in_dim=in_dim, num_classes=num_classes, **cfg)
    if hier:
        from training.v3.head.hier import HierarchicalHead
        was = model.training
        with torch.no_grad():
            pooled_dim = model.eval()(torch.zeros(1, 2, in_dim))["pooled"].shape[-1]
        model.train(was)
        model = HierarchicalHead(model, pooled_dim, dropout=group_dropout)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
