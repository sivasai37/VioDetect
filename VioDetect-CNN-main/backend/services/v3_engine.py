"""
v3_engine.py  (Phase 7.5)
=========================
The v3 analysis behind the job queue: video -> features (vision tower, fp16) -> head ensemble -> answer.

* fast mode (t2, SigLIP2-B, 16 segments) is loaded at start-up; accurate mode (q2, so400m, 8 segments) is
  loaded on first use. Only the job-queue worker calls ``process``, so there is never more than one analysis
  on the GPU.
* Phase 8.5: accurate mode is unloaded again after ``idle_min`` minutes without an accurate job
  (``unload_idle``, called by the job-queue worker between jobs; env VIODETECT_ACCURATE_IDLE_MIN, 0 = never).
  Measured: it frees 832 MB of the MX450's 2,048 MB; the next accurate job loads it again (docs, 8.5).
* Phase 9.1: ``gpu_lock`` is the one GPU lock: upload jobs (``process``), live ticks (``analyze_live``) and the
  idle unload all take it. A live tick never waits: if the lock is taken it raises ``LiveBusy`` at once.
  Live is fast mode only and never loads accurate mode (docs/v3_phase9_live_plan.md).
* The answer is ``HeadEnsemble.answer`` (docs/v3_phase7_backend.md 7.1/7.3) plus video info, timings and the
  ``legacy`` block the current frontend reads (``Primary Prediction`` / ``Detected Category`` /
  ``Confidence Score``).

Legacy block (docs/v3_phase7_plan.md, decisions of 2026-12-06):
  fast:     violent = p_anomalous >= threshold -> "Violent" / "Suspicious activity" / p_anomalous,
            otherwise "Non-Violent" / "NormalVideos" / 1 - p_anomalous. No class claim.
  accurate: class tier -> that class; group tier -> the group name; uncertain -> "Uncertain".
            "Violent" if the binary rule fires or a non-Normal class/group answer is given.
"""

import gc
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import torch

from config import Config
from inference.bundles import MODES, bundle_dir, read_manifest
from inference.heads import HeadEnsemble
from inference import live_frames as lf
from inference.video_features import SiglipVisionEncoder, extract_segments, snapshot_jpeg
from utils.logger import get_logger

logger = get_logger(__name__)

SUSPICIOUS = "Suspicious activity"
LIVE_MODE = "fast"                                 # live never uses accurate mode (Phase 9 plan)


class LiveBusy(RuntimeError):
    """The GPU is in use (an upload job or another live tick); the live tick is skipped, not queued."""
NORMAL = "NormalVideos"


def legacy_block(answer: Dict[str, Any]) -> Dict[str, Any]:
    b = answer["binary"]
    p_anom = float(b["p_anomalous"])
    violent = bool(b["violent"])
    d = answer["decision"]
    if answer["mode"] == "fast":
        if violent:
            return {"Primary Prediction": "Violent", "Detected Category": SUSPICIOUS,
                    "Confidence Score": round(p_anom, 2)}
        return {"Primary Prediction": "Non-Violent", "Detected Category": NORMAL,
                "Confidence Score": round(1 - p_anom, 2)}
    if d["tier"] in ("class", "group"):
        label, conf = d["label"], float(d["confidence"])
        violent = violent or label != NORMAL
    else:
        label, conf = "Uncertain", float(answer["top3"][0]["p"])
    return {"Primary Prediction": "Violent" if violent else "Non-Violent", "Detected Category": label,
            "Confidence Score": round(conf, 2)}


class V3Engine:
    UNLOADABLE = ("accurate",)                 # fast stays loaded: 197 MB, and every upload uses it

    def __init__(self, device: Optional[str] = None, preload: Sequence[str] = ("fast",),
                 idle_min: Optional[float] = None, clock: Callable[[], float] = time.monotonic) -> None:
        dev = device or Config.V3_DEVICE
        if dev == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available; the v3 models run on CPU (much slower).")
            dev = "cpu"
        self.device = dev
        self._models: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self.gpu_lock = threading.Lock()           # one GPU job at a time: uploads, live ticks, idle unload
        self.idle_min = Config.ACCURATE_IDLE_MIN if idle_min is None else float(idle_min)
        self._clock = clock
        self._last_used: Dict[str, float] = {}
        self._unloaded_idle: Dict[str, str] = {}   # mode -> local time it was unloaded (status bar)
        for mode in preload:
            self.load(mode)

    def load(self, mode: str) -> Dict[str, Any]:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        with self._lock:
            if mode not in self._models:
                t = time.time()
                ens = HeadEnsemble.for_mode(mode, device=self.device)
                (_, contract), = ens.manifest["feature_contract"].items()
                enc = SiglipVisionEncoder(contract["model_id"], contract["model_revision"], device=self.device)
                t_w = time.time()
                self._warm_up(ens, enc)
                self._models[mode] = {"ens": ens, "enc": enc, "load_s": round(time.time() - t, 1),
                                      "warmup_s": round(time.time() - t_w, 1)}
                self._last_used[mode] = self._clock()
                self._unloaded_idle.pop(mode, None)
                logger.info(f"v3 {mode} mode loaded in {time.time() - t:.1f}s ({contract['model_id']}); "
                            f"GPU memory {self.gpu_memory()}")
            return self._models[mode]

    @staticmethod
    @torch.no_grad()
    def _warm_up(ens: HeadEnsemble, enc: SiglipVisionEncoder) -> None:
        """One dummy pass at the real batch shapes, so the first upload does not pay the GPU's first-call
        cost (measured 2026-12-06: first fast job 44 s of feature time vs ~10 s afterwards)."""
        n = len(ens.manifest["segment_index"]) * 4                    # 4 frames per segment
        x = torch.zeros(min(n, 32), 3, enc.image_size, enc.image_size, device=enc.device, dtype=enc.dtype)
        enc.encode(x)
        ens.predict(torch.zeros(1, ens.manifest["segments"], ens.manifest["in_dim"]))
        if enc.device.type == "cuda":
            torch.cuda.synchronize()

    def gpu_memory(self) -> Optional[Dict[str, int]]:
        if self.device != "cuda":
            return None
        free, total = torch.cuda.mem_get_info()
        return {"allocated_mb": round(torch.cuda.memory_allocated() / 2**20),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20),
                "reserved_mb": round(torch.cuda.memory_reserved() / 2**20),
                "device_used_mb": round((total - free) / 2**20), "device_total_mb": round(total / 2**20)}

    def idle_unload_info(self, mode: str) -> Dict[str, Any]:
        """Status-bar fields for an unloadable mode."""
        if mode not in self.UNLOADABLE:
            return {}
        out: Dict[str, Any] = {"idle_unload_min": self.idle_min}
        if mode in self._unloaded_idle:
            out["unloaded_at"] = self._unloaded_idle[mode]
        if mode in self._models and self.idle_min > 0:
            left = self.idle_min * 60 - (self._clock() - self._last_used.get(mode, self._clock()))
            out["unload_in_s"] = max(0, round(left))
        return out

    def process(self, path: Path, mode: str, progress: Callable[[str, float], None]) -> Dict[str, Any]:
        with self.gpu_lock:                         # waits for a running live tick (at most one analysis)
            t0 = time.time()
            progress("decode", 0.0)
            try:
                return self._process(path, mode, progress, t0)
            finally:
                self._last_used[mode] = self._clock()
                if self.device == "cuda":
                    torch.cuda.empty_cache()       # hand cached blocks back: 2 GB GPU shared by both modes

    def unload(self, mode: str, reason: str = "manual") -> bool:
        """Drop a mode's models and give the GPU memory back. Only call between jobs (the queue worker does)."""
        with self._lock:
            m = self._models.pop(mode, None)
            if m is None:
                return False
            del m
            gc.collect()
            if self.device == "cuda":
                torch.cuda.empty_cache()
            self._unloaded_idle[mode] = time.strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"v3 {mode} mode unloaded ({reason}); GPU memory {self.gpu_memory()}")
        return True

    def unload_idle(self) -> list:
        """Unload accurate mode when it has not been used for ``idle_min`` minutes (0 = never).
        Called by the job-queue worker only while no job is running or waiting."""
        if self.idle_min <= 0:
            return []
        if not self.gpu_lock.acquire(blocking=False):   # a live tick is running: try at the next idle poll
            return []
        try:
            now = self._clock()
            done = []
            for mode in self.UNLOADABLE:
                if mode in self._models and now - self._last_used.get(mode, now) >= self.idle_min * 60:
                    if self.unload(mode, reason=f"idle {self.idle_min:g} min"):
                        done.append(mode)
            return done
        finally:
            self.gpu_lock.release()

    def analyze_live(self, blobs, timestamps_ms) -> Dict[str, Any]:
        """One live tick (Phase 9.1): JPEG frames of a rolling window -> the fast-mode answer.

        Never waits for the GPU: raises ``LiveBusy`` if an upload job or another tick holds it.
        Raises ``lf.LiveInputError`` for bad frames. Timeline times are seconds from the window start."""
        lf.check_blobs(blobs, timestamps_ms)
        if not self.gpu_lock.acquire(blocking=False):
            raise LiveBusy("GPU busy")
        try:
            t0 = time.time()
            frames = lf.decode_jpegs(blobs)
            m = self.load(LIVE_MODE)               # loaded at start-up; never accurate
            ens, enc = m["ens"], m["enc"]
            lay = lf.window_layout(timestamps_ms, ens.manifest["segment_index"])
            t1 = time.time()
            emb = lf.features_from_frames(frames, enc, lay["pick"])
            if enc.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.time()
            pred = ens.predict(emb[None])
            answer = ens.answer(pred, 0, segment_bounds=lay["segment_bounds"], fps=lay["fps"])
            t3 = time.time()
            answer["legacy"] = legacy_block(answer)
            answer["live"] = {"window_s": lay["duration_s"], "frames": len(blobs),
                              "frame_size": [int(frames.shape[2]), int(frames.shape[1])],
                              "max_sampling_gap_s": lay["max_gap_s"]}
            if answer.get("peak"):                   # the captured frame nearest the peak segment's middle
                seg = int(answer["peak"]["segment"])
                pos = list(ens.manifest["segment_index"]).index(seg) if seg in ens.manifest["segment_index"] else 0
                answer["live"]["peak_frame"] = int(lay["pick"][pos][len(lay["pick"][pos]) // 2])
            answer["timing_s"] = {"decode": round(t1 - t0, 3), "features": round(t2 - t1, 3),
                                  "head": round(t3 - t2, 3), "total": round(time.time() - t0, 3)}
            return answer
        finally:
            if self.device == "cuda":
                torch.cuda.empty_cache()
            self.gpu_lock.release()

    def _process(self, path: Path, mode: str, progress: Callable[[str, float], None], t0: float) -> Dict[str, Any]:
        cold = mode not in self._models           # this job pays the model load (accurate on first use)
        m = self.load(mode)
        ens, enc = m["ens"], m["enc"]
        try:
            f = extract_segments(Path(path), enc, ens.manifest["segment_index"], on_stage=progress)
        except Exception as exc:  # noqa: BLE001 -- unreadable upload
            raise ValueError(f"Could not read this video file ({type(exc).__name__}: {exc})") from exc
        progress("head", 0.95)
        t1 = time.time()
        pred = ens.predict(f["emb"][None])
        answer = ens.answer(pred, 0, segment_bounds=f["segment_bounds"], fps=f["fps"])
        t_head = time.time() - t1
        answer["video"] = {"duration_s": round(f["num_frames"] / f["fps"], 2) if f["fps"] else None,
                           "fps": f["fps"], "frames": f["num_frames"]}
        answer["timing_s"] = {"decode": round(f["timing_s"]["decode"], 2), "features": round(f["timing_s"]["encode"], 2),
                              "head": round(t_head, 3), "total": round(time.time() - t0, 2),
                              "model_loaded_in_job": cold, "model_load": m["load_s"] if cold else 0.0}
        answer["legacy"] = legacy_block(answer)
        if answer.get("peak"):
            try:                                   # snapshot of the peak segment (alerts, Phase 8 UI)
                snap = snapshot_jpeg(Path(path), answer["peak"]["segment"])
                answer["_snapshot_jpeg"] = snap.pop("jpeg")
                answer["snapshot"] = snap
            except Exception:  # noqa: BLE001 -- a missing snapshot must not fail the analysis
                logger.warning("Could not take the peak snapshot", exc_info=True)
        return answer

    def status(self) -> Dict[str, Any]:
        out = {"device": self.device, "gpu_memory": self.gpu_memory(), "modes": {}}
        for mode in MODES:
            entry = {"loaded": mode in self._models, **self.idle_unload_info(mode)}
            if mode in self._models:
                man = self._models[mode]["ens"].manifest
                entry.update({"model": man["name"], "backbones": list(man["feature_contract"]),
                              "segments": man["segments"], "decision": man["decision"]["kind"],
                              "binary_threshold": man["binary_threshold"], "load_s": self._models[mode]["load_s"],
                              "warmup_s": self._models[mode]["warmup_s"]})
            else:                                   # not loaded yet: threshold etc. straight from the bundle
                try:
                    man = read_manifest(bundle_dir(mode), verify=False)
                    entry.update({"model": man["name"], "segments": man["segments"],
                                  "decision": man["decision"]["kind"], "binary_threshold": man["binary_threshold"]})
                except Exception:  # noqa: BLE001 -- status must not fail because a bundle is missing
                    logger.warning(f"Could not read the {mode} bundle manifest", exc_info=True)
            out["modes"][mode] = entry
        return out


def suspicious_label(top1: str, p: float) -> str:
    """Fallback alert label (decision 2026-12-06): "Suspicious activity (most likely <top-1>, p%)"."""
    name = "Normal" if top1 == NORMAL else top1
    return f"{SUSPICIOUS} (most likely {name}, {p * 100:.0f}%)"


def alert_for(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Which alert (if any) an answer raises. Decision 2026-12-06: **every CRITICAL video sends an alert**
    (CRITICAL = legacy "Violent" = binary flag fired, or an accurate class/group answer other than NormalVideos).

    fast:     flagged (p_anomalous >= validated threshold) -> "Suspicious activity"; slider not applied.
    accurate: class/group other than NormalVideos -> that label if its calibrated confidence >= the slider,
              else the ``fallback`` (notification_service applies the slider and switches to it);
              any other CRITICAL result (uncertain, or "NormalVideos" while the flag fires) ->
              "Suspicious activity (most likely <top-1>, p%)", slider not applied.
              Not CRITICAL -> no alert.
    ``basis``: "binary" = confidence is p_anomalous (with ``threshold``); "class" = calibrated confidence.
    The 60 s cooldown per source applies to all of them (notification_service)."""
    b = result["binary"]
    if result["mode"] == "fast":
        if b["violent"]:
            return {"category": SUSPICIOUS, "confidence": float(b["p_anomalous"]),
                    "respect_settings_threshold": False, "basis": "binary", "threshold": b.get("threshold")}
        return None
    d = result["decision"]
    named = d["tier"] in ("class", "group") and d["label"] != NORMAL
    if not (named or b["violent"]):
        return None
    top = result["top3"][0]
    fallback = {"category": suspicious_label(top["class"], float(top["p"])), "confidence": float(b["p_anomalous"]),
                "basis": "binary", "threshold": b.get("threshold")}
    if named:
        return {"category": d["label"], "confidence": float(d["confidence"]), "respect_settings_threshold": True,
                "basis": "class", "fallback": fallback}
    return {**fallback, "respect_settings_threshold": False}


def on_job_done(job_id: str, result: Dict[str, Any], detection_id: int) -> None:
    """JobQueue hook: send alerts for a finished analysis."""
    a = alert_for(result)
    if a is None:
        return
    if not Config.ALERTS_ENABLED:
        logger.info(f"Alert for job {job_id} not sent (VIODETECT_ALERTS=0): {a['category']} {a['confidence']:.2f}")
        return
    from services.notification_service import NotificationService
    filename = result.get("filename", job_id)
    live = result.get("live") or {}                # Phase 9.2: live ticks: cooldown per camera, [SIMULATED]
    NotificationService.trigger_alerts(filename=filename, primary_prediction="Violent",
                                       detected_category=a["category"], confidence_score=a["confidence"],
                                       respect_settings_threshold=a["respect_settings_threshold"],
                                       basis=a.get("basis", "class"), threshold=a.get("threshold"),
                                       fallback=a.get("fallback"),
                                       mode=result["mode"], peak=result.get("peak"),
                                       snapshot_path=(result.get("snapshot") or {}).get("path"),
                                       source=live.get("source") or filename,
                                       simulated=bool(live.get("simulated")))
