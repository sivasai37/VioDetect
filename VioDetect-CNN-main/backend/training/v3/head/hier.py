"""
hier.py
=======
Phase 5 (d): group -> class head, as a wrapper around any head in model.py.

The wrapped head keeps its own class logits l (and everything else: attention, MIL anomaly
timeline, segment logits). A new linear layer on the head's pooled video vector predicts the
group (groups.py: Theft, Violence, Fire, and the singleton classes). The video output becomes

    log p(c) = log_softmax(group_logits)[g(c)] + log_softmax_{c' in g(c)}(l)[c]

so the usual cross-entropy on ``video_logits`` is exactly -log p(group) - log p(class | group):
the group decision is learned explicitly, and the within-group decision (Fighting vs Assault vs
Abuse) only competes inside its group. For singleton groups p(c) = p(group).

``video_logits`` are normalised log-probabilities, so softmax(video_logits) = p and every caller
(predict, metrics, ensembles, calibration) works unchanged.
"""

from typing import Dict, Optional

import torch
import torch.nn as nn

from training.v3.head.groups import CLASS_TO_GROUP, GROUP_NAMES


class HierarchicalHead(nn.Module):
    def __init__(self, base: nn.Module, pooled_dim: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.base = base
        self.group_head = nn.Sequential(nn.Dropout(dropout), nn.Linear(pooled_dim, len(GROUP_NAMES)))
        self.register_buffer("class_to_group", torch.tensor(CLASS_TO_GROUP, dtype=torch.long), persistent=False)

    def _within_group_log_softmax(self, logits: torch.Tensor) -> torch.Tensor:
        """log_softmax of ``logits`` [..., C] restricted to each class's own group."""
        G = len(GROUP_NAMES)
        idx = self.class_to_group.expand_as(logits)
        mx = torch.full(logits.shape[:-1] + (G,), float("-inf"), device=logits.device, dtype=logits.dtype)
        mx = mx.scatter_reduce(-1, idx, logits, reduce="amax", include_self=True)
        shifted = logits - mx.gather(-1, idx)
        denom = torch.zeros_like(mx).scatter_add(-1, idx, shifted.exp())
        return shifted - denom.gather(-1, idx).log()

    def combine(self, class_logits: torch.Tensor, group_logits: torch.Tensor) -> torch.Tensor:
        log_pg = torch.log_softmax(group_logits, -1)
        return log_pg.gather(-1, self.class_to_group.expand_as(class_logits)) + \
            self._within_group_log_softmax(class_logits)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        out = dict(self.base(x, mask))
        group_logits = self.group_head(out["pooled"])
        out["group_logits"] = group_logits
        out["class_logits"] = out["video_logits"]
        out["video_logits"] = self.combine(out["video_logits"], group_logits)
        return out

    # text-initialised heads: keep their pull-back loss and no-decay parameters
    def extra_loss(self) -> torch.Tensor:
        return self.base.extra_loss() if hasattr(self.base, "extra_loss") else torch.zeros(())

    def no_decay_parameters(self):
        return list(self.base.no_decay_parameters()) if hasattr(self.base, "no_decay_parameters") else []
