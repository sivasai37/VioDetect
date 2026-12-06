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

## 7.2 Video → features parity and real MX450 times

**Code**
- `backend/inference/video_features.py`: `SiglipVisionEncoder` loads the **vision tower only** (`SiglipVisionModel`), fp16 on CUDA, at the revision pinned in the bundle's feature contract; any other revision is refused. `extract_segments()` reuses the training sampling, decoding and preprocessing code (`training/v3/extract`) and decodes only the bundle's segment positions.
- `backend/inference/parity_check.py`: the run below.

**so400m weights:** `google/siglip2-so400m-patch14-384@e8e48729…`. Only `model.safetensors` (4,544,143,072 bytes) and the two configs were downloaded, into `D:\kiran\.cache\huggingface` (53 min). The sha256 `9f4f4a49…` equals the Hugging Face LFS hash for that revision. Loaded as a vision tower: 428 M parameters in fp16; the text tower is never loaded.

**Run:** 2026-12-06 17:53–18:33, as a hidden scheduled task, one GPU job. NVIDIA GeForce MX450, torch 2.5.1+cu121. 20 Anomaly_Test videos (one per class, then random, seed 0), 18–485 s long, 320×240. Each mode had one untimed warm-up video. Raw output: `training/v3/logs/p72_parity.json`.

| | fast (t2, SigLIP2-B, 16 seg) | accurate (q2, so400m, 8 seg) |
|---|---|---|
| sampling (num_frames, fps, segment bounds) = Kaggle | 20 / 20 | 20 / 20 |
| cosine, local vs Kaggle segment embeddings (min over all segments) | 0.99999 | 1.0000 (rounded) |
| top-1 class, local vs Kaggle features | 20 / 20 | 20 / 20 |
| decision (tier + label), local vs Kaggle | 20 / 20 | 20 / 20 |
| max abs difference in ensemble probabilities | 0.00024 | 0.00041 |
| max abs difference in p_anomalous | 0.00016 | 0.00031 |
| model load (once, from the D: cache) | 10.9 s | 30.5 s |
| peak GPU memory | 291 MB | 1,189 MB |
| **time per video: median (min–max)** | **12.9 s (10.4–18.8)** | **94.2 s (67.8–95.8)** |
| of which decode | 3.1 s (0.8–7.0) | 1.2 s (0.5–3.6) |
| of which encode | 9.7 s (9.6–10.0) | 92.4 s (65.7–94.1) |
| of which heads | 0.03 s | 0.03 s |

- **Parity holds.** Features computed from the raw video on the laptop equal the Kaggle features to fp16 precision, and every answer is the same.
- **Time hardly depends on video length.** A fixed number of frames is encoded: 64 for fast, 32 at 384 px for accurate. Only decoding grows with length.
- The accurate encode time varied between 66 and 94 s for the same amount of work (32 images). GPU clocks weren't logged, so the cause is not established; the laptop's power or thermal state is the likely one.
- These measured times replace the earlier estimates: fast ~10 s → **~13 s**, accurate ~1.7 min → **~1.5 min**.

Tests: `training/v3/tests/test_phase7_video.py` runs on CPU. It checks that sampling equals the Kaggle features and that cosine is > 0.999 on 2 segments of one video, and that a wrong revision is refused.

```
python -m inference.parity_check --n 20 --modes fast,accurate --device cuda --out training\v3\logs\p72_parity.json
```
