# VioDetect v3 — Phase 7: Flask backend for the v3 models

Status: 2026-12-06. The plan and decisions are in `v3_phase7_plan.md`. Each step below is added when it is finished and tested.

## 7.1 Model bundles + inference core

**Code**
- `backend/inference/bundles.py`: bundle layout, mode definitions, manifest reading and sha256 checks.
- `backend/inference/make_bundles.py`: builds the bundles from the run folders. It copies files (never moves them) and refuses to overwrite without `--force`; with `--force` the old bundle goes to `model/v3/_old/`.
- `backend/inference/heads.py`: `HeadEnsemble` (predict + answer).
- `training/v3/head/model.py`: `build_model(..., text=)` lets the app pass the text embeddings stored in the bundle.

**Bundles** (`backend/model/v3/<mode>/`, git-ignored; rebuild with `python -m inference.make_bundles` from `backend/`)

| mode | source run | backbone (feature contract) | segments used | temperature | decision |
|---|---|---|---|---|---|
| fast | `app_fast_t2_siglip/final`, 4 members + text embeddings | `google/siglip2-base-patch16-224@75de2d55…` | 16 of 32 (positions 1, 3, …, 31) | 1.185 | top-3 only |
| accurate | `app_q2_mil_so400m/final`, 4 members | `google/siglip2-so400m-patch14-384@e8e48729…` | 8 of 32 (positions 2, 6, …, 30) | 0.878 | three-tier at 0.80: τ_class 0.646, τ_group 0.629 |

- Each manifest records the source run, git commit, segment positions, temperature, thresholds and the sha256 of every file. A bundle whose files don't match is refused at load time.
- `binary_threshold` is still empty. It gets fitted on validation in 7.3.

**The answer**
- `HeadEnsemble.answer()` applies the temperature and decision rule with the *same* functions as the offline calibration (`calibrate.apply_temperature` and `calibrate.decide`).
- It returns: decision tier and label, calibrated top-3, group probabilities, `p_anomalous`, the MIL top-k anomaly score, and a per-segment timeline in seconds, from the video's segment bounds.

**Exact-reproduction test** (`training/v3/tests/test_phase7_bundles.py`): CPU only, on the cached features of the 290 Anomaly_Test videos, both modes.

| check | fast | accurate |
|---|---|---|
| probabilities vs `predictions_<k>seg.csv` (stored to 4 decimals) | max abs diff 5.0e-5 | max abs diff 5.0e-5 |
| top-1 class vs CSV | 290 / 290 | 290 / 290 |
| vs `train_head.predict` on the run folder's own checkpoints (probs, anomaly, segment scores, attention) | ≤ 1e-6 | ≤ 1e-6 |
| temperature + thresholds reproduce the calibration report's Anomaly_Test block | – (top-3 only) | identical |
| `answer()` tier/label = `calibrate.decide` | top3_only for all | identical for all 290 |
| tampered member file | refused (sha256) | – |

All 59 v3 tests pass, including the earlier phases.
