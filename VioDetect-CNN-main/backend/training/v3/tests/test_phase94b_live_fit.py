"""Phase 9.4b: live windows (browser-style capture -> the live path), the Kaggle notebook, and the stream-style fit
(CPU, fakes and synthetic scores; no GPU, no model download)."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import torch

BACKEND = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BACKEND))

from inference import fit_live as fl  # noqa: E402
from inference import live_frames as lf  # noqa: E402
from inference import live_windows as lw  # noqa: E402
from inference.live_config import live_threshold  # noqa: E402
from training.v3.common.env import V3_DIR  # noqa: E402

FAST_SEGMENTS = list(range(1, 32, 2))
KAGGLE = V3_DIR / "kaggle"


class FakeEncoder:
    """Embedding = mean pixel value after the real SigLIP preprocessing (as in the 9.1 tests)."""
    device = torch.device("cpu")
    dtype = torch.float32
    image_size = 32
    model = SimpleNamespace(config=SimpleNamespace(hidden_size=4))

    def encode(self, x):
        return x.mean(dim=(1, 2, 3))[:, None].repeat(1, 4)


class FakeReader:
    """decord-like reader: frame i is a 640x480 image of value i % 256."""

    def __init__(self, n=900, fps=30.0):
        self.n, self.fps, self.asked = n, fps, []

    def __len__(self):
        return self.n

    def get_avg_fps(self):
        return self.fps

    def get_batch(self, idx):
        self.asked.append(list(idx))
        return SimpleNamespace(asnumpy=lambda: np.stack([np.full((480, 640, 3), i % 256, np.uint8) for i in idx]))


# ------------------------------------------------------------------------------------------- windows
@pytest.mark.parametrize("dur,expected", [(10.0, [0.0]), (16.0, [0.0]), (31.0, [0.0, 15.0]), (31.5, [0.0, 7.75, 15.5])])
def test_window_starts(dur, expected):
    assert lw.window_starts(dur) == expected


@pytest.mark.parametrize("dur", [16.01, 47.3, 72.0, 600.0, 4730.0])
def test_windows_cover_the_video_at_most_15_s_apart(dur):
    s = lw.window_starts(dur)
    assert s[0] == 0.0 and s[-1] == pytest.approx(dur - 16.0, abs=1e-3)
    assert max(np.diff(s)) <= 15.0 + 1e-6
    assert len(s) == int(np.ceil((dur - 16.0) / 15.0)) + 1                    # the fewest windows that do it


def test_capture_times_are_8_fps():
    t = lw.capture_times(30.0, 100.0)
    assert len(t) == 128 and t[0] == 30.0 and np.allclose(np.diff(t), 0.125)
    assert len(lw.capture_times(0.0, 10.0)) == 80                            # short video: up to its end


def test_window_jpegs_capture_like_the_browser():
    vr = FakeReader(n=900, fps=30.0)
    times = lw.capture_times(2.0, 30.0)
    blobs, stamps = lw.window_jpegs(vr, times)
    assert vr.asked[0] == np.round(times * 30.0).astype(int).tolist()        # frame shown at t = round(t * fps)
    img = cv2.imdecode(np.frombuffer(blobs[0], np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (240, 320, 3)                                       # resized to 320x240
    assert np.allclose(np.diff(stamps), 125.0) and stamps[0] == lw.STAMP0_MS + 2000.0
    same = lw.encode_jpeg(np.full((240, 320, 3), 60, np.uint8))
    ok, ref = cv2.imencode(".jpg", np.full((240, 320, 3), 60, np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 85])
    assert same == ref.tobytes()                                            # quality 85, no resize at 320x240


def test_window_features_are_the_live_path_of_analyze_live():
    vr = FakeReader(n=900, fps=30.0)
    blobs, stamps = lw.window_jpegs(vr, lw.capture_times(1.0, 30.0))
    emb, lay = lw.window_features(blobs, stamps, FakeEncoder(), FAST_SEGMENTS)
    frames = lf.decode_jpegs(blobs)                                         # by hand, in analyze_live's order
    ref_lay = lf.window_layout(stamps, FAST_SEGMENTS)
    ref = lf.features_from_frames(frames, FakeEncoder(), ref_lay["pick"])
    assert torch.equal(emb, ref) and np.array_equal(lay["pick"], ref_lay["pick"])
    assert emb.shape == (16, 4)


def test_video_windows_record_and_skips_windows_the_app_refuses():
    enc = FakeEncoder()
    rec = lw.video_windows(FakeReader(n=900, fps=30.0), lw.window_starts(30.0), 30.0, enc, FAST_SEGMENTS)
    assert rec["emb"].shape == (2, 16, 4) and rec["emb"].dtype == torch.float16
    assert rec["frames"].tolist() == [128, 128] and rec["starts"].tolist() == [0.0, 14.0]
    assert rec["skipped"] == [] and (rec["max_gap_s"] < 0.125 + 1e-6).all()
    short = lw.video_windows(FakeReader(n=104, fps=30.0), [0.0], 3.47, enc, FAST_SEGMENTS)   # 3.47 s video
    assert short["emb"].shape == (0, 16, 4) and "at least 4 s" in short["skipped"][0]["error"]


# ------------------------------------------------------------------------------------------- window list + notebook
@pytest.fixture(scope="module")
def window_list():
    return json.loads((KAGGLE / "live_window_list.json").read_text(encoding="utf-8"))


def test_window_list_is_validation_only(window_list):
    split = json.loads((V3_DIR / "runs" / "app_fast_t2_siglip" / "final" / "split.json").read_text(encoding="utf-8"))
    val = {v for _, va in split["members"] for v in va}
    ids = [v["video_id"] for v in window_list["videos"]]
    assert len(ids) == len(set(ids)) == 1102 and set(ids) == val
    assert not set(ids) & set(split["test"])
    man = {v["video_id"]: v for v in json.loads((V3_DIR / "data" / "manifest.json").read_text(encoding="utf-8"))["videos"]}
    assert all(man[v]["anomaly_split"] != "test" for v in ids)               # no Anomaly_Test video
    c = window_list["metadata"]["counts"]
    assert (c["anomalous"], c["normal"], c["windows"]) == (808, 294, 13399)
    assert sum(len(v["starts"]) for v in window_list["videos"]) == 13399


def test_window_list_metadata_matches_the_fast_bundle_and_the_code(window_list):
    from inference.bundles import bundle_dir, read_manifest
    m, bm = window_list["metadata"], read_manifest(bundle_dir("fast"), verify=False)
    assert m["segment_index"] == bm["segment_index"] == FAST_SEGMENTS
    assert (m["model_id"], m["model_revision"]) == ("google/siglip2-base-patch16-224",
                                                    "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")
    assert m["capture"] == lw.CAPTURE
    for v in window_list["videos"][:50]:
        assert v["starts"] == lw.window_starts(v["duration_sec"]) and v["sha256"] and v["size"]


def test_notebook_embeds_the_backend_files_verbatim(window_list):
    nb = json.loads((KAGGLE / "viodetect_v3_live_windows.ipynb").read_text(encoding="utf-8"))
    written = {}
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "code" and s.startswith("%%writefile "):
            first, body = s.split("\n", 1)
            written[first.split(" ", 1)[1]] = body
    from training.v3.kaggle.make_live_notebook import EMBEDDED, PINS
    for rel in EMBEDDED:
        repo = (BACKEND / rel).read_text(encoding="utf-8")                  # (cells drop the final newline)
        assert written[f"/tmp/v3_code/backend/{rel}"].rstrip("\n") == repo.rstrip("\n"), rel
    assert json.loads(written["/tmp/v3_code/live_window_list.json"]) == window_list
    import decord
    import transformers
    assert PINS == f"decord=={decord.__version__} transformers=={transformers.__version__}"   # as on the laptop
    src = "".join("".join(c["source"]) for c in nb["cells"])
    assert "--prepare-only" in src and 'MODE = "timing"' in src and "--resume-from" in src


# ------------------------------------------------------------------------------------------- fit
def _scores():
    """4 anomalous videos (one never above 0.5), 2 normal videos with 4 windows each, 15 s apart."""
    a = lambda c, p: {"class_name": c, "starts": np.arange(len(p)) * 15.0, "p": np.array(p, float)}
    return {"a1": a("Fighting", [0.2, 0.9]), "a2": a("Fighting", [0.8]), "a3": a("Arson", [0.6, 0.3]),
            "a4": a("Arson", [0.1, 0.4]), "n1": a("NormalVideos", [0.7, 0.7, 0.1, 0.7]),
            "n2": a("NormalVideos", [0.1, 0.2, 0.3, 0.1]), "empty": a("Fighting", [])}


def test_stream_point_counts():
    pt = fl.stream_point(_scores(), 0.5)
    assert pt["anomalous"]["videos"] == 4 and pt["anomalous"]["caught"] == 3          # a video with no window is left out
    assert pt["anomalous"]["recall_by_class"] == {"Arson": "1/2", "Fighting": "2/2"}
    n = pt["normal"]
    assert (n["windows"], n["windows_flagged"], n["videos_with_a_flag"]) == (8, 3, 1)
    assert n["false_alarms_per_tick"] == pytest.approx(3 / 8, abs=1e-4)
    assert n["false_alarms_per_hour_at_15s"] == pytest.approx(3 / 8 * 240, abs=0.1)   # 240 ticks per hour
    hours = 8 / 240
    assert n["info_incidents_per_hour_with_60s_cooldown"] == pytest.approx(round(1 / hours, 1))  # 0 s, then 45 s < 60
    assert n["info_two_flagged_ticks_in_a_row_per_hour"] == pytest.approx(round(1 / hours, 1))


def test_fit_picks_the_highest_threshold_catching_the_target():
    s = _scores()
    res = fl.fit(s, fast_threshold=0.707)
    for target, pt in res["points"].items():
        t = pt["threshold"]
        assert pt["anomalous"]["recall"] >= float(target)
        higher = fl.stream_point(s, t + 1e-6)["anomalous"]["recall"]
        assert higher < float(target)                                     # any higher t misses the target
    assert res["chosen_target"] == "0.95" and res["chosen_threshold"] == pytest.approx(0.4)   # 4/4 caught
    assert res["videos_without_a_window"] == ["empty"] and "at_fast_threshold" in res


def test_verify_finds_missing_and_bad_files(tmp_path):
    meta = {"model_id": "m", "model_revision": "r", "segment_index": FAST_SEGMENTS, "dim": 4, "capture": lw.CAPTURE}
    wl = {"metadata": meta, "videos": [
        {"video_id": "v1", "class_name": "Fighting", "duration_sec": 31.0, "starts": [0.0, 15.0]},
        {"video_id": "v2", "class_name": "NormalVideos", "duration_sec": 20.0, "starts": [0.0, 4.0]},
        {"video_id": "v3", "class_name": "NormalVideos", "duration_sec": 10.0, "starts": [0.0]}]}

    def rec(W, starts, D=4, **kw):
        r = {"emb": torch.zeros(W, 16, D, dtype=torch.float16), "starts": torch.tensor(starts, dtype=torch.float64),
             "frames": torch.full((W,), 128, dtype=torch.int32), "window_s": torch.full((W,), 16.0),
             "max_gap_s": torch.full((W,), 0.06), "jpeg_bytes": torch.full((W,), 1000), "skipped": [],
             "video": {"num_frames": 930, "fps": 30.0, "planned_duration_s": 31.0},
             "model_id": "m", "model_revision": "r", "segment_index": FAST_SEGMENTS, "capture": lw.CAPTURE}
        r.update(kw)
        return r
    torch.save(rec(2, [0.0, 15.0]), tmp_path / "v1.pt")
    torch.save(rec(2, [0.0, 4.0], D=3, video={"num_frames": 600, "fps": 30.0}), tmp_path / "v2.pt")
    r = fl.verify(tmp_path, wl)
    assert not r["ok"] and r["missing"] == ["v3"] and r["videos_found"] == 2
    assert r["bad"] == [{"video_id": "v2", "problems": ["shape (2, 16, 3)"]}]
    assert r["windows_expected"] == 5 and r["windows_found"] == 4
    torch.save(rec(2, [0.0, 4.0], video={"num_frames": 600, "fps": 30.0}), tmp_path / "v2.pt")
    torch.save(rec(0, [], skipped=[{"start": 0.0, "error": "too short"}],
                   video={"num_frames": 300, "fps": 30.0}), tmp_path / "v3.pt")
    r = fl.verify(tmp_path, wl)
    assert r["ok"] and r["skipped"] == [{"video_id": "v3", "start": 0.0, "error": "too short"}]
    assert r["groups"] == {"anomalous": {"videos": 1, "windows": 2}, "normal": {"videos": 2, "windows": 2}}


def test_oof_scorer_uses_the_member_that_did_not_train_on_the_video():
    sc = fl.OOFScorer()
    split = json.loads((fl.fast_split_dir() / "split.json").read_text(encoding="utf-8"))
    vid = split["members"][2][1][0]
    assert sc.owner[vid] == 2
    p = sc.score(vid, torch.zeros(3, 16, 768))
    assert p.shape == (3,) and np.all((p >= 0) & (p <= 1))
    with pytest.raises(ValueError, match="no out-of-fold member"):
        sc.score(split["test"][0], torch.zeros(1, 16, 768))
    sc.check_contract("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2")
    with pytest.raises(ValueError):
        sc.check_contract("google/siglip2-base-patch16-224", "other")


def test_apply_writes_a_fitted_live_threshold(tmp_path):
    fit_file = tmp_path / "fit.json"
    fit_file.write_text(json.dumps(fl.fit(_scores())), encoding="utf-8")
    out = tmp_path / "live_threshold.json"
    cfg = fl.apply(fit_file, out)
    assert cfg["fitted"] and cfg["threshold"] == pytest.approx(0.4) and cfg["target_recall"] == 0.95
    lt = live_threshold(0.707, out)
    assert lt["fitted"] and lt["threshold"] == pytest.approx(0.4)


def test_repo_live_threshold_is_the_approved_fit():
    """Applied 2026-12-11 after approval: the 0.95 target of logs/p94b_fit.json."""
    lt = live_threshold(0.707)
    assert lt["fitted"] is True and lt["threshold"] == pytest.approx(0.713649)
    fit = json.loads((V3_DIR / "logs" / "p94b_fit.json").read_text(encoding="utf-8"))
    assert fit["chosen_target"] == "0.95" and fit["chosen_threshold"] == pytest.approx(lt["threshold"])


def test_parity_summary_reports_jpeg_byte_differences():
    row = lambda loc, kag, dp: {"jpeg_bytes_local": loc, "jpeg_bytes_kaggle": kag, "cos_min": 0.999,
                                "cos_mean": 0.9995, "abs_dp": dp}
    s = fl.parity_summary([row(1000, 1000, 0.001), row(1010, 1000, 0.003), row(990, 1000, 0.002)])
    j = s["jpeg"]
    assert (j["windows_identical_total_bytes"], j["windows_differing"], j["max_abs_byte_diff"]) == (1, 2, 10)
    assert j["max_rel_diff"] == pytest.approx(0.01) and j["median_rel_diff"] == pytest.approx(0.01)
    assert s["max_abs_dp"] == pytest.approx(0.003) and s["median_abs_dp"] == pytest.approx(0.002)


def test_fit_reports_p_distributions():
    res = fl.fit(_scores())
    n = res["normal_window_p"]
    assert n["n"] == 8 and n["max"] == pytest.approx(0.7) and n["median"] == pytest.approx(0.25)
    assert res["anomalous_video_max_p"]["n"] == 4 and res["anomalous_video_max_p"]["max"] == pytest.approx(0.9)


def test_stream_point_per_scene_counts():
    ps = fl.stream_point(_scores(), 0.5)["normal"]["per_scene"]     # n1: 3/4 flagged, n2: 0/4
    assert (ps["videos_0_flagged"], ps["videos_under_10pct_flagged"], ps["videos_over_50pct_flagged"]) == (1, 1, 1)
    assert ps["mean_video_flag_rate"] == pytest.approx(0.375)
