"""
vision_weights.py  (Phase 7.6)
==============================
Low-memory loading of the SigLIP vision towers.

``SiglipVisionModel.from_pretrained(<full SigLIP checkpoint>)`` reads the whole checkpoint (text tower
included, fp32) before keeping the vision part: for so400m this took ~9.7 GB of commit memory on the laptop
(measured 2026-12-06) and crashed the server when the 8 GB machine was busy.

``vision_fp16_dir`` therefore derives, once, a vision-only fp16 copy of the pinned checkpoint:

    <HF_HOME>/../viodetect/vision_fp16/<model>@<revision>/{config.json, model.safetensors, source.json}

It is read tensor by tensor from the cached ``model.safetensors`` (memory-mapped) and cast with
``tensor.to(float16)`` -- the same cast ``from_pretrained(torch_dtype=float16)`` applies -- so the weights are
identical (tested). ``source.json`` records the source repo, revision, file size and sha256.
"""

import hashlib
import json
import os
from pathlib import Path

import torch


def _cache_root() -> Path:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return hf_home.parent / "viodetect" / "vision_fp16"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def vision_fp16_dir(model_id: str, revision: str) -> Path:
    """Directory loadable with ``SiglipVisionModel.from_pretrained``; created on first use (no download:
    the pinned checkpoint must already be in the Hugging Face cache)."""
    out = _cache_root() / f"{model_id.replace('/', '--')}@{revision}"
    if (out / "source.json").exists():
        return out
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig

    src = Path(hf_hub_download(model_id, "model.safetensors", revision=revision, local_files_only=True))
    cfg = AutoConfig.from_pretrained(model_id, revision=revision, local_files_only=True)
    tensors = {}
    with safe_open(str(src), framework="pt") as f:
        for key in f.keys():
            if key.startswith("vision_model."):
                t = f.get_tensor(key)
                tensors[key] = t.to(torch.float16).contiguous() if t.is_floating_point() else t
    if not tensors:
        raise ValueError(f"{src}: no vision_model.* tensors")
    tmp = out.with_name(out.name + ".partial")
    tmp.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(tmp / "model.safetensors"), metadata={"format": "pt"})
    vcfg = cfg.vision_config
    vcfg.torch_dtype = "float16"
    vcfg.save_pretrained(str(tmp))
    (tmp / "source.json").write_text(json.dumps({
        "model_id": model_id, "revision": revision, "source_file": src.name,
        "source_bytes": src.stat().st_size, "source_sha256": _sha256(src),
        "tensors": len(tensors), "dtype": "float16",
        "note": "vision_model.* tensors of the pinned checkpoint, cast with tensor.to(float16)"}, indent=1),
        encoding="utf-8")
    os.replace(tmp, out)
    return out
