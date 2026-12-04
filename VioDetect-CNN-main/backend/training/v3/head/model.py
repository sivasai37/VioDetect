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
                "seg_anomaly": self.anomaly(h).squeeze(-1), "attention": w}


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
        return {"video_logits": self.classifier(self.drop(self.norm(pooled))), "seg_logits": seg_logits,
                "seg_anomaly": seg_anomaly, "attention": m.squeeze(-1) / m.sum(1).clamp(min=1)}


MODELS = {"mil": TemporalMILHead, "linear": LinearProbe}


def build_model(model_cfg: dict, in_dim: int, num_classes: int, normal_index: int) -> nn.Module:
    cfg = dict(model_cfg)
    kind = cfg.pop("type")
    if kind == "linear":
        cfg["normal_index"] = normal_index
    return MODELS[kind](in_dim=in_dim, num_classes=num_classes, **cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
