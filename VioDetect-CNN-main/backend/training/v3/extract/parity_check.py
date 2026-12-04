"""
parity_check.py
===============
Compares features of the same videos extracted in two environments (Kaggle T4 /
torch 2.x vs local MX450 / torch 2.5.1). Training uses Kaggle features while API
inference (Phase 7) extracts locally, so both must agree.

Per video and backbone it checks:
* sampling metadata is identical (num_frames, fps, stride, clip indices),
* per-segment cosine similarity of the embeddings (min / mean),
* relative L2 error, VideoMAE K400 top-1 agreement per segment, X-CLIP argmax agreement.

``--kaggle`` may be a features folder or a ``features_v3*.tar`` (read in place).

    venv-v3\\Scripts\\python training\\v3\\extract\\parity_check.py ^
        --local D:\\kiran\\.tmp\\v3_smoke\\features --kaggle training\\v3\\features_v3_full.tar
"""

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

import torch
import torch.nn.functional as F

DIRS = {"videomae": "videomae_base_k400", "siglip": "siglip2_base_224", "xclip": "xclip_b32_zeroshot"}
COS_PASS = 0.99          # fp16 + different GPU / torch / cuDNN: expect > 0.999 when the pipeline matches


def _load_bytes(b: bytes) -> dict:
    return torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)


class Source:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.tar = tarfile.open(path) if path.is_file() else None
        self.members = {m.name: m for m in self.tar.getmembers()} if self.tar else None

    def get(self, backbone: str, vid: str):
        rel = f"{DIRS[backbone]}/{vid}.pt"
        if self.tar is not None:
            m = self.members.get(f"features/{rel}")
            return _load_bytes(self.tar.extractfile(m).read()) if m else None
        p = self.path / rel
        return torch.load(p, map_location="cpu", weights_only=True) if p.exists() else None

    def ids(self, backbone: str):
        if self.tar is not None:
            pre = f"features/{DIRS[backbone]}/"
            return {n[len(pre):-3] for n in self.members if n.startswith(pre) and n.endswith(".pt")}
        return {p.stem for p in (self.path / DIRS[backbone]).glob("*.pt")}


def compare(a: dict, b: dict, backbone: str) -> dict:
    out = {"meta_equal": all(_eq(a.get(k), b.get(k)) for k in ("num_frames", "stride", "clip_idx")),
           "fps_a": a.get("fps"), "fps_b": b.get("fps"),
           "decode_backend": [a.get("decode_backend"), b.get("decode_backend")]}
    if backbone in ("videomae", "siglip"):
        ea, eb = a["emb"].float(), b["emb"].float()
        cos = F.cosine_similarity(ea, eb, dim=-1)
        out.update(cos_min=float(cos.min()), cos_mean=float(cos.mean()),
                   rel_l2=float((ea - eb).norm() / eb.norm()))
        if backbone == "videomae":
            out["k400_top1_agree"] = float((a["k400_logits"].float().argmax(-1) == b["k400_logits"].float().argmax(-1))
                                           .float().mean())
        out["pass"] = out["meta_equal"] and out["cos_min"] >= COS_PASS
    else:
        sa, sb = a["seg_logits"].float(), b["seg_logits"].float()
        out.update(seg_logit_max_abs_diff=float((sa - sb).abs().max()),
                   seg_argmax_agree=float((sa.argmax(-1) == sb.argmax(-1)).float().mean()),
                   video_argmax_equal=bool(a["video_logits"].argmax() == b["video_logits"].argmax()))
        out["pass"] = out["meta_equal"] and out["seg_argmax_agree"] >= 0.9
    return out


def _eq(x, y) -> bool:
    if isinstance(x, torch.Tensor) or isinstance(y, torch.Tensor):
        return isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor) and torch.equal(x.long(), y.long())
    return x == y


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", required=True, help="features folder extracted locally")
    ap.add_argument("--kaggle", required=True, help="Kaggle features folder or features_v3*.tar")
    ap.add_argument("--ids", default=None, help="comma-separated video_ids (default: all common)")
    ap.add_argument("--out", default=None, help="write the JSON report here")
    args = ap.parse_args()

    local, kaggle = Source(Path(args.local)), Source(Path(args.kaggle))
    report = {"cos_pass_threshold": COS_PASS, "videos": {}}
    for bb in DIRS:
        ids = local.ids(bb) & kaggle.ids(bb)
        if args.ids:
            ids &= set(args.ids.split(","))
        for vid in sorted(ids):
            report["videos"].setdefault(vid, {})[bb] = compare(local.get(bb, vid), kaggle.get(bb, vid), bb)
    if not report["videos"]:
        sys.exit("No common videos between the two sources.")
    report["all_pass"] = all(r["pass"] for v in report["videos"].values() for r in v.values())

    for vid, per in report["videos"].items():
        for bb, r in per.items():
            detail = (f"cos min {r['cos_min']:.5f} mean {r['cos_mean']:.5f} relL2 {r['rel_l2']:.4f}"
                      if "cos_min" in r else f"seg argmax agree {r['seg_argmax_agree']:.2f} "
                                             f"max|dlogit| {r['seg_logit_max_abs_diff']:.3f}")
            extra = f" k400 top1 agree {r['k400_top1_agree']:.2f}" if "k400_top1_agree" in r else ""
            print(f"{'PASS' if r['pass'] else 'FAIL'} {vid:<28} {bb:<9} meta={'ok' if r['meta_equal'] else 'DIFF'} "
                  f"{detail}{extra}")
    print("ALL PASS" if report["all_pass"] else "SOME CHECKS FAILED")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
