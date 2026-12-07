r"""
gpu_memory_check.py  (Phase 8.5, item 7)
=========================================
Measures GPU memory per mode, and whether unloading accurate mode gives it back. Plan only: the engine does
not unload anything yet (docs/v3_phase8_frontend_plan.md, 8.5 "GPU memory").
No database, no alerts: V3Engine.process only reads the video file. One GPU job: stop the backend first.

    cd backend
    venv-v3\Scripts\python -m inference.gpu_memory_check <video.mp4> training\v3\logs\p85_gpu_memory.json
"""
import gc, json, subprocess, sys, time
from pathlib import Path

import torch
from services.v3_engine import V3Engine

VIDEO = Path(sys.argv[1])
rows = []


def smi():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout.strip()
    used, total = [int(x) for x in out.split(",")]
    return used, total


def snap(step, eng, extra=None):
    g = eng.gpu_memory() if eng else None
    used, total = smi()
    r = {"step": step, "nvidia_smi_used_mb": used, "nvidia_smi_total_mb": total}
    if g:
        r.update({k: g[k] for k in ("allocated_mb", "peak_allocated_mb", "reserved_mb", "device_used_mb")})
    if extra:
        r.update(extra)
    rows.append(r)
    print(json.dumps(r), flush=True)


snap("0 nothing loaded", None)
t = time.time()
eng = V3Engine(preload=("fast",))
snap("1 fast loaded (start-up)", eng, {"load_s": round(time.time() - t, 1)})
torch.cuda.reset_peak_memory_stats()
a = eng.process(VIDEO, "fast", lambda *_: None)
snap("2 after one fast analysis", eng, {"total_s": a["timing_s"]["total"], "p": a["binary"]["p_anomalous"]})
t = time.time()
eng.load("accurate")
snap("3 fast + accurate loaded", eng, {"load_s": round(time.time() - t, 1)})
torch.cuda.reset_peak_memory_stats()
a = eng.process(VIDEO, "accurate", lambda *_: None)
snap("4 after one accurate analysis", eng, {"total_s": a["timing_s"]["total"], "p": a["binary"]["p_anomalous"]})
torch.cuda.reset_peak_memory_stats()
a = eng.process(VIDEO, "fast", lambda *_: None)
snap("5 fast analysis while accurate loaded", eng, {"total_s": a["timing_s"]["total"]})
with eng._lock:
    eng._models.pop("accurate")
gc.collect()
torch.cuda.empty_cache()
snap("6 accurate unloaded (del + gc + empty_cache)", eng)
t = time.time()
eng.load("accurate")
snap("7 accurate reloaded", eng, {"load_s": round(time.time() - t, 1)})
Path(sys.argv[2]).write_text(json.dumps(rows, indent=1))
