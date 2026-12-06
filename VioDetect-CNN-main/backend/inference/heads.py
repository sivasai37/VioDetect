"""
heads.py
========
Loads a model bundle and turns segment features into the app's answer.

* ``HeadEnsemble.predict`` reproduces ``train_head.predict`` + the ensemble rule (mean of the members'
  softmax probabilities; per-segment anomaly = mean of the members' sigmoid scores), on the bundle's
  segment positions.
* ``HeadEnsemble.answer`` applies the bundle's temperature and decision rule, using the *same* functions as
  the offline calibration (``training/v3/head/calibrate.py``: ``apply_temperature``, ``decide``), so the app
  cannot drift from the numbers in docs/v3_phase5_results.md.
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from inference.bundles import bundle_dir, read_manifest  # noqa: E402
from training.v3.head.calibrate import G as GROUP_MATRIX  # noqa: E402
from training.v3.head.calibrate import apply_temperature, decide  # noqa: E402
from training.v3.head.model import build_model, masked_topk_mean  # noqa: E402


class HeadEnsemble:
    def __init__(self, path: Union[str, Path], device: Union[str, torch.device] = "cpu", verify: bool = True) -> None:
        self.path = Path(path)
        self.manifest = read_manifest(self.path, verify=verify)
        self.device = torch.device(device)
        m = self.manifest
        text = None
        if (self.path / "text_embeddings.pt").exists():
            text = torch.load(self.path / "text_embeddings.pt", map_location="cpu", weights_only=True)
        layout = [(b, m["dims"][b]) for b in m["backbones"]]
        self.models = []
        for rel in sorted(r for r in m["files"] if r.startswith("members/")):
            ck = torch.load(self.path / rel, map_location="cpu", weights_only=True)
            model = build_model(ck["config"]["model"], ck["in_dim"], len(m["class_names"]), ck["normal_index"],
                                layout=layout, text=text)
            model.load_state_dict(ck["state_dict"])
            self.models.append(model.to(self.device).eval())
        self.class_names: List[str] = m["class_names"]
        self.normal_index: int = m["normal_index"]
        self.segment_index: List[int] = m["segment_index"]

    @classmethod
    def for_mode(cls, mode: str, device="cpu", root: Optional[Path] = None) -> "HeadEnsemble":
        return cls(bundle_dir(mode, root), device=device)

    # ------------------------------------------------------------------
    def select_segments(self, x: torch.Tensor) -> torch.Tensor:
        """[N, T, D] with T = base_segments (cached layout) or T = segments (already selected)."""
        T = x.shape[1]
        if T == self.manifest["base_segments"] and T != self.manifest["segments"]:
            return x[:, self.segment_index]
        if T != self.manifest["segments"]:
            raise ValueError(f"got {T} segments; bundle expects {self.manifest['base_segments']} "
                             f"(cached layout) or {self.manifest['segments']}")
        return x

    @torch.no_grad()
    def predict(self, x: Union[np.ndarray, torch.Tensor], batch: int = 256) -> Dict[str, np.ndarray]:
        """x: [N, T, D] (or [T, D]) float features in the bundle's backbone order. Returns numpy arrays:
        probs [N, C] (ensemble mean, uncalibrated), anomaly [N] (MIL top-k), seg_anomaly [N, k], attention [N, k]."""
        x = torch.as_tensor(x, dtype=torch.float32)
        if x.dim() == 2:
            x = x[None]
        if x.shape[-1] != self.manifest["in_dim"]:
            raise ValueError(f"feature dim {x.shape[-1]} != bundle in_dim {self.manifest['in_dim']}")
        x = self.select_segments(x)
        per_model = []
        for model in self.models:
            out = {k: [] for k in ("probs", "anomaly", "seg_anomaly", "attention")}
            for b in range(0, x.shape[0], batch):
                xb = x[b:b + batch].to(self.device)
                mask = torch.ones(xb.shape[:2], dtype=torch.bool, device=self.device)
                o = model(xb, mask)
                out["probs"].append(torch.softmax(o["video_logits"], -1).cpu())
                out["anomaly"].append(torch.sigmoid(masked_topk_mean(o["seg_anomaly"], mask,
                                                                     self.manifest["mil_topk"])).cpu())
                out["seg_anomaly"].append(torch.sigmoid(o["seg_anomaly"]).cpu())
                out["attention"].append(o["attention"].cpu())
            per_model.append({k: torch.cat(v).numpy() for k, v in out.items()})
        return {k: np.mean([p[k] for p in per_model], axis=0) for k in per_model[0]}

    # ------------------------------------------------------------------
    def calibrated(self, probs: np.ndarray) -> np.ndarray:
        return apply_temperature(np.asarray(probs, dtype=np.float64).reshape(-1, len(self.class_names)),
                                 self.manifest["temperature"])

    def answer(self, pred: Dict[str, np.ndarray], i: int = 0, segment_bounds: Optional[Sequence] = None,
               fps: Optional[float] = None) -> dict:
        """The app's answer for video ``i`` of ``pred`` (see docs/v3_phase7_plan.md, "Result JSON").
        ``segment_bounds``: [base_segments, 2] frame bounds of the video's segments (as extracted); with
        ``fps`` they give the timeline in seconds."""
        m = self.manifest
        p = self.calibrated(pred["probs"][i])                # [1, C]
        pc = p[0]
        top3 = np.argsort(-pc)[:3]
        decision = m["decision"]
        if decision["kind"] == "three_tier":
            d = decide(p, decision["thresholds"])[0]
            out_decision = {"tier": d["tier"], "label": d["answer"], "confidence": d["confidence"]}
            if d["tier"] == "group":
                out_decision["likely"] = d["likely"]
        else:
            out_decision = {"tier": "top3_only", "label": None, "confidence": float(pc.max())}
        groups = (p @ GROUP_MATRIX)[0]
        p_anom = float(1.0 - pc[self.normal_index])
        thr = m.get("binary_threshold")
        timeline = []
        seg = pred["seg_anomaly"][i]
        for j, s in enumerate(seg):
            row = {"segment": int(self.segment_index[j]), "score": float(s)}
            if segment_bounds is not None and fps:
                a, b = segment_bounds[self.segment_index[j]]
                row["t_start"], row["t_end"] = float(a) / fps, float(b) / fps
            timeline.append(row)
        peak = max(timeline, key=lambda r: r["score"]) if timeline else None
        return {
            "mode": m["mode"],
            "model": {"name": m["name"], "backbones": {b: f"{c['model_id']}@{c['model_revision']}"
                                                       for b, c in m["feature_contract"].items()},
                      "segments": m["segments"], "bundle_commit": m["source"]["git_commit"]},
            "decision": out_decision,
            "top3": [{"class": self.class_names[int(c)], "p": float(pc[c])} for c in top3],
            "groups": {g: float(v) for g, v in zip(m["group_names"], groups)},
            "binary": {"p_anomalous": p_anom,
                       "violent": (p_anom >= thr) if thr is not None else None,
                       "threshold": thr},
            "anomaly_topk": float(pred["anomaly"][i]),
            "timeline": timeline,
            "peak": peak,
        }
