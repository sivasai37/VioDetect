"""
dataset_stats.py
================
Builds the Phase 1 dataset report from ``data/manifest.json``:

* videos per class per official split (Anomaly train/test, AR folds 1-4)
* durations, FPS, resolution, corrupted / undecodable files
* leakage cross-checks (V2 splits vs official splits, AR folds, duplicates)
* anomalous-segment coverage on Anomaly_Test (how small the crime window is)

Outputs ``docs/v3_dataset_stats.md`` and ``data/dataset_stats.json``.
Every number in the report is computed here from the manifest.

Usage (from backend/, inside venv-v3)::

    venv-v3\\Scripts\\python training\\v3\\data\\dataset_stats.py
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # backend/

from utils.constants import CLASS_NAMES  # noqa: E402
from training.v3.common.env import BACKEND_DIR, DATA_DIR  # noqa: E402
from training.v3.data.ucf_splits import ar_fold_conflicts  # noqa: E402

MANIFEST_JSON = DATA_DIR / "manifest.json"
STATS_JSON = DATA_DIR / "dataset_stats.json"
REPORT_MD = BACKEND_DIR.parent / "docs" / "v3_dataset_stats.md"
FOLDS = (1, 2, 3, 4)


def md_table(df: pd.DataFrame) -> str:
    df = df.reset_index()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in row) + " |")
    return "\n".join(lines)


def main() -> None:
    manifest = json.loads(MANIFEST_JSON.read_text(encoding="utf-8"))
    meta, df = manifest["metadata"], pd.DataFrame(manifest["videos"])
    df["class_name"] = pd.Categorical(df["class_name"], categories=CLASS_NAMES, ordered=True)
    present = df[df["rel_path"].notna()]
    stats: dict = {"generated_at": datetime.now().isoformat(timespec="seconds"),
                   "manifest_generated_at": meta["generated_at"]}

    # --- Inventory -----------------------------------------------------------
    inv = df.groupby("collection").agg(videos=("video_id", "count"),
                                       on_disk=("rel_path", lambda s: int(s.notna().sum())),
                                       size_gb=("size_bytes", lambda s: round(s.sum() / 1e9, 2)))
    status = df["status"].value_counts().rename("videos").to_frame()
    stats["inventory"] = inv.to_dict(orient="index")
    stats["status_counts"] = df["status"].value_counts().to_dict()

    # --- Per-class split counts -----------------------------------------------
    per_class = pd.DataFrame(index=CLASS_NAMES)
    per_class["on_disk"] = present.groupby("class_name", observed=False).size()
    per_class["anomaly_train"] = present[present["anomaly_split"] == "train"].groupby("class_name", observed=False).size()
    per_class["anomaly_test"] = present[present["anomaly_split"] == "test"].groupby("class_name", observed=False).size()
    for k in FOLDS:
        col = f"ar_fold{k}"
        per_class[f"AR{k} train"] = present[present[col] == "train"].groupby("class_name", observed=False).size()
        per_class[f"AR{k} test"] = present[present[col] == "test"].groupby("class_name", observed=False).size()
    per_class = per_class.fillna(0).astype(int)
    per_class.loc["TOTAL"] = per_class.sum()
    stats["per_class"] = per_class.to_dict(orient="index")

    # --- Durations / fps / resolution -----------------------------------------
    ok = present[present["probe_ok"] == True]  # noqa: E712
    dur = ok.groupby("class_name", observed=False)["duration_sec"].agg(
        n="count", min="min", median="median", mean="mean", max="max", total="sum")
    dur["total_h"] = dur.pop("total") / 3600
    dur = dur.round(1)
    dur_coll = ok.groupby("collection")["duration_sec"].agg(n="count", median="median", mean="mean",
                                                             total=lambda s: s.sum() / 3600).round(1)
    dur_coll = dur_coll.rename(columns={"total": "total_h"})
    fps = ok["fps"].round(0).value_counts().sort_index().rename("videos").to_frame()
    fps.index = fps.index.map(lambda v: f"{v:g}")
    fps.index.name = "fps"
    res = (ok["width"].astype(int).astype(str) + "x" + ok["height"].astype(int).astype(str)).value_counts()
    res = res.rename("videos").to_frame().head(10)
    res.index.name = "resolution"
    stats["duration_by_class"] = dur.to_dict(orient="index")
    stats["fps_counts"] = fps["videos"].to_dict()
    stats["resolution_counts_top10"] = res["videos"].to_dict()

    # --- Problems -------------------------------------------------------------
    corrupt = df[(df["rel_path"].notna()) & (df["probe_ok"] != True)]  # noqa: E712
    missing = df[df["rel_path"].isna()]
    dups = df[df["duplicate_of"].notna()]
    stats["corrupted"] = corrupt[["video_id", "probe_error"]].to_dict(orient="records")
    stats["missing"] = missing["video_id"].tolist()
    stats["duplicates"] = dups[["video_id", "duplicate_of"]].to_dict(orient="records")
    stats["split_entries_without_video"] = meta.get("split_entries_without_video", [])

    # --- Leakage cross-checks -------------------------------------------------
    fold_leaks = {k: len(v) for k, v in ar_fold_conflicts().items()}
    ar_any = df[[f"ar_fold{k}" for k in FOLDS]].notna().any(axis=1)
    ar_test_any = (df[[f"ar_fold{k}" for k in FOLDS]] == "test").any(axis=1)
    v2 = df[df["v2_split"].notna()]
    v2_leak = v2[v2["anomaly_split"] == "test"]
    v2_leak_table = v2_leak.groupby("v2_split").size().rename("videos").to_frame()
    v2_leak_table.index.name = "v2_split"
    old43 = df[df["v2_split"] == "test"]
    dup_cross = dups.merge(df[["video_id", "collection", "anomaly_split"]], left_on="duplicate_of",
                           right_on="video_id", suffixes=("", "_orig"))
    stats["leakage"] = {
        "videos_in_both_train_and_test_within_a_fold": fold_leaks,
        "ar_videos_total": int(ar_any.sum()),
        "ar_videos_also_in_anomaly_test": int((ar_any & (df["anomaly_split"] == "test")).sum()),
        "ar_test_videos_also_in_anomaly_test": int((ar_test_any & (df["anomaly_split"] == "test")).sum()),
        "v2_videos_matched": int(len(v2)),
        "v2_videos_in_anomaly_test": v2_leak.groupby("v2_split")["video_id"].apply(list).to_dict(),
        "old43_test_videos_matched": int(len(old43)),
        "old43_in_anomaly_test": old43[old43["anomaly_split"] == "test"]["video_id"].tolist(),
        "duplicates_crossing_collections": dup_cross[["video_id", "collection", "duplicate_of",
                                                      "collection_orig"]].to_dict(orient="records"),
    }

    # --- Anomalous-segment coverage on Anomaly_Test ----------------------------
    ann = ok[(ok["anomaly_split"] == "test") & (ok["collection"] == "anomaly")].copy()
    ann["anomalous_frames"] = ann["temporal_annotation"].apply(
        lambda iv: sum(e - s + 1 for s, e in iv) if isinstance(iv, list) else None)
    ann["anomalous_fraction"] = ann["anomalous_frames"] / ann["frame_count"]
    cov = ann.groupby("class_name", observed=True)["anomalous_fraction"].agg(
        n="count", median="median", mean="mean", min="min", max="max").round(3)
    stats["anomalous_fraction_by_class"] = cov.to_dict(orient="index")
    overall_cov = ann["anomalous_fraction"].describe().round(3).to_dict()
    stats["anomalous_fraction_overall"] = overall_cov

    STATS_JSON.write_text(json.dumps(stats, indent=1, default=str), encoding="utf-8")

    # --- Markdown report ------------------------------------------------------
    L = stats["leakage"]
    parts = [
        "# VioDetect v3 — Dataset Statistics (Phase 1)",
        "",
        f"Generated {stats['generated_at']} by `backend/training/v3/data/dataset_stats.py` from "
        f"`data/manifest.json` (manifest built {meta['generated_at']}).",
        f"Sources: videos `{meta['video_repo']}`, splits `{meta['split_repo']}`.",
        "",
        "## 1. Inventory", "", md_table(inv), "", md_table(status), "",
        "## 2. Videos per class per official split", "",
        "`anomaly_*` = Anomaly_Detection split (Anomaly_Test is used for binary acc / ROC-AUC / frame-AUC only). "
        "`AR k` = Action-Recognition fold k (primary 14-class benchmark).", "",
        md_table(per_class), "",
        "## 3. Durations (seconds, decodable videos)", "", md_table(dur), "", md_table(dur_coll), "",
        "## 4. FPS and resolution", "", md_table(fps), "", md_table(res), "",
        "## 5. Corrupted, missing, duplicate files", "",
        f"* Undecodable / failed probe: **{len(corrupt)}**"
        + ("" if corrupt.empty else " — " + ", ".join(f"`{r.video_id}` ({r.probe_error})"
                                                      for r in corrupt.itertuples())),
        f"* Missing (not on disk): **{len(missing)}**"
        + ("" if missing.empty else " — " + ", ".join(f"`{v}`" for v in missing['video_id'])),
        f"* Official split entries with no video: **{len(stats['split_entries_without_video'])}**"
        + ("" if not stats["split_entries_without_video"] else " — "
           + ", ".join(f"`{v}`" for v in stats["split_entries_without_video"][:30])),
        f"* Byte-identical duplicates (SHA-256): **{len(dups)}**"
        + ("" if dups.empty else " — " + ", ".join(f"`{r.video_id}` = `{r.duplicate_of}`"
                                                   for r in dups.itertuples())),
        "",
        "## 6. Leakage cross-checks", "",
        f"* Videos in both train and test of the same AR fold: {L['videos_in_both_train_and_test_within_a_fold']}",
        f"* AR videos: {L['ar_videos_total']}; of these also in Anomaly_Test: {L['ar_videos_also_in_anomaly_test']} "
        f"(AR test-fold videos in Anomaly_Test: {L['ar_test_videos_also_in_anomaly_test']}). "
        "The two official protocols overlap, so each protocol trains its own head; "
        "the deployed model excludes all Anomaly_Test videos.",
        f"* V2 Dataset videos matched by SHA-256: {L['v2_videos_matched']}. V2 videos that are in Anomaly_Test:",
        "", md_table(v2_leak_table) if not v2_leak_table.empty else "_none_", "",
        "Leaked IDs per V2 split (excluded from any V2-vs-V3 comparison on Anomaly_Test):", "",
        *[f"* **{k}** ({len(v)}): " + ", ".join(f"`{x}`" for x in sorted(v))
          for k, v in L["v2_videos_in_anomaly_test"].items()],
        "",
        f"* Old 43-video V2 test set matched: {L['old43_test_videos_matched']}; "
        f"of these in Anomaly_Test: {len(L['old43_in_anomaly_test'])}.",
        "",
        "## 7. How small is the crime window? (Anomaly_Test temporal annotations)", "",
        "Fraction of frames inside the annotated anomalous interval(s), per crime video. "
        "This is the weak-label (MIL) problem in numbers: uniformly sampled frames mostly miss the event.", "",
        md_table(cov), "",
        f"Overall: {overall_cov}",
        "",
    ]
    REPORT_MD.parent.mkdir(parents=True, exist_ok=True)
    REPORT_MD.write_text("\n".join(parts), encoding="utf-8")
    print(f"Wrote {REPORT_MD}\nWrote {STATS_JSON}")


if __name__ == "__main__":
    main()
