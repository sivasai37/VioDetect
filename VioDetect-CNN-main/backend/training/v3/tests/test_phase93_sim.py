"""Phase 9.3: simulated CCTV feed backend: list / stream local Anomaly_Test videos (manifest ids only), sim ticks
need a listed video, simulated incidents carry the video's ground truth. Temporary manifest and files."""
import csv
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_phase92_live import FRAMES, STAMPS, LiveEngine, live, tick  # noqa: E402,F401
from test_phase7_api import client_factory  # noqa: E402,F401

from services.sim_videos import SimVideos  # noqa: E402

COLS = ["video_id", "class_name", "anomaly_split", "status", "rel_path", "duration_sec"]


def make_data(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    rows = [
        ("test_normal__Normal_Videos_003_x264", "NormalVideos", "test", "verified", "raw/n/Normal_Videos_003_x264.mp4", "94.07", True),
        ("test__Robbery102_x264", "Robbery", "test", "verified", "raw/r/Robbery102_x264.mp4", "61.0", True),
        ("test__Shooting008_x264", "Shooting", "test", "verified", "raw/s/Shooting008_x264.mp4", "40.0", False),  # not on disk
        ("train__Robbery001_x264", "Robbery", "train", "verified", "raw/r/Robbery001_x264.mp4", "80.0", True),   # not test
    ]
    data.mkdir()
    with open(data / "manifest.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        for vid, cls, split, st, rel, dur, exists in rows:
            w.writerow([vid, cls, split, st, rel, dur])
            if exists:
                p = data / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"\x00\x00\x00\x18ftypmp42" + bytes(range(256)) * 400)   # ~100 KB fake mp4
    return data


@pytest.fixture
def sim(tmp_path):
    return SimVideos(make_data(tmp_path))


def test_lists_only_local_test_videos_normal_first(sim):
    ids = [r["id"] for r in sim.list()]
    assert ids == ["test_normal__Normal_Videos_003_x264", "test__Robbery102_x264"]
    r = sim.list()[1]
    assert r == {"id": "test__Robbery102_x264", "class": "Robbery", "name": "Robbery102_x264.mp4",
                 "duration_s": 61.0, "size_mb": 0.1}
    assert "_path" not in r and "rel_path" not in json.dumps(sim.list())


def test_ids_only_never_paths(sim):
    assert sim.path("test__Robbery102_x264").name == "Robbery102_x264.mp4"
    for bad in ("../manifest.csv", "raw/r/Robbery102_x264.mp4", "train__Robbery001_x264", "test__Shooting008_x264"):
        assert sim.path(bad) is None and sim.ground_truth(bad) is None
    assert sim.ground_truth("test__Robbery102_x264") == {"class": "Robbery", "split": "UCF-Crime Anomaly_Test",
                                                         "video_id": "test__Robbery102_x264"}


def test_routes_list_and_stream_with_range(live, sim):
    client, app, alerts, eng = live()
    app.extensions["viodetect_v3"]["sim"] = sim
    assert [r["id"] for r in client.get("/api/v3/live/sim/videos").get_json()] == [r["id"] for r in sim.list()]
    full = client.get("/api/v3/live/sim/videos/test__Robbery102_x264")
    assert full.status_code == 200 and full.mimetype == "video/mp4"
    part = client.get("/api/v3/live/sim/videos/test__Robbery102_x264", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.data) == 100                    # seekable in the browser
    assert client.get("/api/v3/live/sim/videos/train__Robbery001_x264").status_code == 404
    assert client.get("/api/v3/live/sim/videos/..%2Fmanifest.csv").status_code == 404


def sim_tick(client, vid):
    data = {"frames": [(io.BytesIO(b), f"f{i}.jpg") for i, b in enumerate(FRAMES)], "timestamps": json.dumps(STAMPS),
            "source": "SIM-Robbery102", "kind": "sim", **({"sim_video_id": vid} if vid is not None else {})}
    return client.post("/api/v3/live/analyze", data=data, content_type="multipart/form-data")


@pytest.mark.parametrize("vid", [None, "", "train__Robbery001_x264", "../x"])
def test_sim_tick_needs_a_listed_video(live, sim, vid):
    client, app, alerts, eng = live()
    app.extensions["viodetect_v3"]["sim"] = sim
    r = sim_tick(client, vid)
    assert r.status_code == 400 and "sim_video_id" in r.get_json()["error"]
    assert eng.live_calls == 0


def test_simulated_incident_shows_ground_truth(live, sim):
    client, app, alerts, eng = live()
    app.extensions["viodetect_v3"]["sim"] = sim
    j = sim_tick(client, "test__Robbery102_x264").get_json()
    assert j["simulated"] is True and j["incident"] == "created"
    inc = client.get(f"/history/{j['incident_id']}").get_json()
    assert inc["ground_truth"] == {"class": "Robbery", "split": "UCF-Crime Anomaly_Test", "video_id": "test__Robbery102_x264"}
    assert inc["details"]["live"]["sim_video_id"] == "test__Robbery102_x264"
    assert alerts[0]["simulated"] is True
