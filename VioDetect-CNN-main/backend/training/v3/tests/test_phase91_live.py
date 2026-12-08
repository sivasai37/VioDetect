"""Phase 9.1: live frames -> the training layout, fast-only live analysis, one GPU lock (CPU, fakes, no model files)."""
import sys
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from inference import live_frames as lf  # noqa: E402
from services import v3_engine  # noqa: E402
from services.v3_engine import LiveBusy, V3Engine  # noqa: E402

FAST_SEGMENTS = list(range(1, 32, 2))          # 16 of 32, as the fast bundle (positions 1, 3, ..., 31)


def jpeg(value=128, w=320, h=240):
    ok, buf = cv2.imencode(".jpg", np.full((h, w, 3), value, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert ok
    return buf.tobytes()


def stamps(n=128, fps=8.0, jitter_ms=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 1000.0 / fps + 1_700_000_000_000.0
    return np.sort(t + rng.uniform(-jitter_ms, jitter_ms, n)).tolist()


# ------------------------------------------------------------------------------------------- sampling
def test_30fps_capture_reproduces_the_training_layout_exactly():
    t = stamps(n=480, fps=30.0)                                    # 16 s at 30 fps = the virtual video itself
    lay = lf.window_layout(t, FAST_SEGMENTS)
    s = lf.cs.segment_clip_indices(480, 30.0)
    sub = lf.cs.sub_positions(lf.cs.CLIP_LEN, lf.cs.SIGLIP_FRAMES_PER_CLIP)
    assert lay["num_frames"] == 480
    np.testing.assert_array_equal(lay["pick"], s["clip_idx"][FAST_SEGMENTS][:, sub])
    assert lay["max_gap_s"] < 1e-6


def test_8fps_capture_picks_within_half_a_frame_period():
    lay = lf.window_layout(stamps(n=128, fps=8.0), FAST_SEGMENTS)
    assert lay["pick"].shape == (16, 4)
    assert lay["duration_s"] == pytest.approx(16.0)
    assert lay["max_gap_s"] < 0.125                                   # within one frame period everywhere
    rel = (np.asarray(stamps()) - stamps()[0]) / 1000.0
    inner = lay["pick"][1:-1]                                         # away from the window edges: half a period
    s = lf.cs.segment_clip_indices(lay["num_frames"], 30.0)
    sub = lf.cs.sub_positions(lf.cs.CLIP_LEN, lf.cs.SIGLIP_FRAMES_PER_CLIP)
    target = s["clip_idx"][FAST_SEGMENTS][1:-1][:, sub] / 30.0
    assert np.max(np.abs(rel[inner] - target)) <= 0.0625 + 1e-9
    assert lay["pick"].min() >= 0 and lay["pick"].max() <= 127
    jit = lf.window_layout(stamps(n=128, fps=8.0, jitter_ms=20), FAST_SEGMENTS)   # browser timer jitter
    assert jit["max_gap_s"] < 0.125 + 0.04


def test_segment_bounds_give_a_timeline_inside_the_window():
    lay = lf.window_layout(stamps(), FAST_SEGMENTS)
    end_s = lay["segment_bounds"][-1][1] / lay["fps"]
    assert end_s == pytest.approx(16.0, abs=0.05)


# ------------------------------------------------------------------------------------------- input checks
@pytest.mark.parametrize("blobs,ts,msg", [
    ([b"x"] * 10, stamps(10), "at least 16"),
    ([b"x"] * 161, stamps(161), "at most 160"),
    ([b"x" * 200_001] + [b"x"] * 20, stamps(21), "limit is 200000"),
    ([b"x"] * 20, stamps(21), "20 frames but 21 timestamps"),
    ([b"x"] * 20, stamps(20)[::-1], "capture order"),
    ([b"x"] * 20, stamps(20, fps=30.0), "at least 4 s"),
])
def test_bad_input_is_refused(blobs, ts, msg):
    with pytest.raises(lf.LiveInputError, match=msg):
        lf.check_blobs(blobs, ts)


def test_total_size_limit():
    with pytest.raises(lf.LiveInputError, match="in total"):
        lf.check_blobs([b"x" * 60_000] * 150, stamps(150))


def test_decode_jpegs():
    frames = lf.decode_jpegs([jpeg(10), jpeg(200)])
    assert frames.shape == (2, 240, 320, 3) and frames.dtype == np.uint8
    assert abs(int(frames[1].mean()) - 200) <= 2
    with pytest.raises(lf.LiveInputError, match="not a readable JPEG"):
        lf.decode_jpegs([jpeg(), b"not a jpeg"])
    with pytest.raises(lf.LiveInputError, match="160x120"):
        lf.decode_jpegs([jpeg(), jpeg(w=160, h=120)])


class FakeEncoder:
    """Embedding = mean pixel value after the real SigLIP preprocessing, so grouping can be checked."""
    device = torch.device("cpu")
    dtype = torch.float32
    image_size = 32

    def encode(self, x):
        return x.mean(dim=(1, 2, 3))[:, None].repeat(1, 4)


def test_features_average_the_4_picked_frames_of_each_segment():
    frames = np.stack([np.full((24, 32, 3), v, np.uint8) for v in range(0, 256, 2)])   # 128 distinct frames
    pick = lf.window_layout(stamps(), FAST_SEGMENTS)["pick"]
    emb = lf.features_from_frames(frames, FakeEncoder(), pick, chunk=7)               # odd chunk on purpose
    assert emb.shape == (16, 4)
    per_frame = FakeEncoder().encode(lf.bb.preprocess_siglip(lf.bb.frames_to_tensor(frames, torch.device("cpu")), 32))[:, 0]
    expected = per_frame[torch.from_numpy(pick)].mean(1)
    torch.testing.assert_close(emb[:, 0], expected.half().float())


# ------------------------------------------------------------------------------------------- engine
class FakeEns:
    manifest = {"segment_index": FAST_SEGMENTS, "segments": 16}

    def __init__(self):
        self.calls = 0

    def predict(self, x):
        assert x.shape[:2] == (1, 16)
        self.calls += 1
        return {"probs": np.zeros((1, 14))}

    def answer(self, pred, i, segment_bounds=None, fps=None):
        a, b = segment_bounds[13]
        return {"mode": "fast", "decision": {"tier": "top3_only", "label": None, "confidence": 0.5},
                "top3": [{"class": "Robbery", "p": 0.5}, {"class": "Stealing", "p": 0.2}, {"class": "Burglary", "p": 0.1}],
                "binary": {"p_anomalous": 0.9, "violent": True, "threshold": 0.707},
                "timeline": [{"segment": 13, "score": 1.0, "t_start": a / fps, "t_end": b / fps}],
                "peak": {"segment": 13, "score": 1.0, "t_start": a / fps, "t_end": b / fps}}


def live_engine(monkeypatch):
    e = V3Engine(device="cpu", preload=(), idle_min=10)
    ens = FakeEns()
    e._models["fast"] = {"ens": ens, "enc": FakeEncoder(), "load_s": 0.0, "warmup_s": 0.0}
    loaded = []
    real_load = e.load
    monkeypatch.setattr(e, "load", lambda mode: (loaded.append(mode), real_load(mode))[1])
    return e, ens, loaded


def test_analyze_live_fast_only_with_timings(monkeypatch):
    e, ens, loaded = live_engine(monkeypatch)
    a = e.analyze_live([jpeg(v % 256) for v in range(128)], stamps())
    assert loaded == ["fast"] and "accurate" not in e._models        # never accurate
    assert a["legacy"]["Primary Prediction"] == "Violent"
    assert a["live"]["frames"] == 128 and a["live"]["frame_size"] == [320, 240]
    assert a["live"]["window_s"] == pytest.approx(16.0)
    assert 0 <= a["live"]["peak_frame"] < 128
    assert a["peak"]["t_start"] == pytest.approx(6.5, abs=0.05)       # segment 13 of 32 on a 16-s window = 6.5 s
    assert set(a["timing_s"]) == {"decode", "features", "head", "total"}
    assert not e.gpu_lock.locked()                                     # released


def test_live_tick_never_waits_for_the_gpu(monkeypatch):
    e, ens, _ = live_engine(monkeypatch)
    with e.gpu_lock:                                                   # an upload job is on the GPU
        with pytest.raises(LiveBusy):
            e.analyze_live([jpeg()] * 32, stamps(32, fps=4.0))
    assert ens.calls == 0


def test_bad_frames_are_refused_before_taking_the_gpu(monkeypatch):
    e, _, _ = live_engine(monkeypatch)
    with pytest.raises(lf.LiveInputError):
        e.analyze_live([jpeg()] * 5, stamps(5))
    assert not e.gpu_lock.locked()


def test_upload_job_holds_the_lock_so_a_live_tick_is_busy(monkeypatch):
    e, _, _ = live_engine(monkeypatch)
    inside, release = threading.Event(), threading.Event()

    def slow(path, mode, progress, t0):
        inside.set()
        release.wait(5)
        return {"ok": True}

    monkeypatch.setattr(e, "_process", slow)
    t = threading.Thread(target=lambda: e.process(Path("x.mp4"), "fast", lambda *a: None))
    t.start()
    assert inside.wait(5)
    with pytest.raises(LiveBusy):
        e.analyze_live([jpeg()] * 32, stamps(32, fps=4.0))
    release.set()
    t.join(5)
    assert not e.gpu_lock.locked()


def test_idle_unload_skips_while_the_gpu_is_busy(monkeypatch):
    e, _, _ = live_engine(monkeypatch)
    e._models["accurate"] = {"ens": object(), "enc": object(), "load_s": 0, "warmup_s": 0}
    e._last_used["accurate"] = e._clock() - 3600
    with e.gpu_lock:
        assert e.unload_idle() == []                                   # a live tick is running: try later
    assert e.unload_idle() == ["accurate"]
    assert v3_engine.LIVE_MODE == "fast"
