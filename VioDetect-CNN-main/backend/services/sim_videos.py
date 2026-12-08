"""
sim_videos.py  (Phase 9.3)
==========================
The simulated CCTV feed plays a stored UCF-Crime **Anomaly_Test** video in the browser as if it were a live
camera. This lists the test videos that are present on this PC (from the Phase 1 manifest) and maps an id to
its file. Only ids from the manifest are accepted: the browser never sends a path.

Ground truth of a simulated incident = the video's manifest class (UCF-Crime Anomaly_Test).
"""

import csv
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

V3_DATA = Path(__file__).resolve().parents[1] / "training" / "v3" / "data"


class SimVideos:
    def __init__(self, data_dir: Path = V3_DATA) -> None:
        self.data_dir = Path(data_dir)
        self._rows: Optional[Dict[str, Dict[str, Any]]] = None
        self._lock = threading.Lock()

    def _load(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            if self._rows is None:
                rows: Dict[str, Dict[str, Any]] = {}
                manifest = self.data_dir / "manifest.csv"
                if manifest.exists():
                    with open(manifest, encoding="utf-8", newline="") as f:
                        for r in csv.DictReader(f):
                            if r.get("anomaly_split") != "test" or r.get("status") not in ("verified", "ok", ""):
                                continue
                            path = self.data_dir / r["rel_path"]
                            if not path.is_file():
                                continue
                            rows[r["video_id"]] = {
                                "id": r["video_id"], "class": r["class_name"],
                                "name": Path(r["rel_path"]).name,
                                "duration_s": round(float(r["duration_sec"]), 1) if r.get("duration_sec") else None,
                                "size_mb": round(path.stat().st_size / 2**20, 1), "_path": path}
                self._rows = rows
            return self._rows

    def list(self) -> List[Dict[str, Any]]:
        """Public list (no paths), normal videos first, then by class and name."""
        out = [{k: v for k, v in r.items() if k != "_path"} for r in self._load().values()]
        return sorted(out, key=lambda r: (r["class"] != "NormalVideos", r["class"], r["name"]))

    def path(self, video_id: str) -> Optional[Path]:
        r = self._load().get(video_id)
        return r["_path"] if r else None

    def ground_truth(self, video_id: str) -> Optional[Dict[str, str]]:
        r = self._load().get(video_id)
        if not r:
            return None
        return {"class": r["class"], "split": "UCF-Crime Anomaly_Test", "video_id": r["id"]}


SIM_VIDEOS = SimVideos()
