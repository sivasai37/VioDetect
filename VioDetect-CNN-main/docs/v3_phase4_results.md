# VioDetect v3: Phase 4.1–4.2 results

Status: 2026-12-05. Every number below comes from a run folder under `backend/training/v3/runs/`, through `python -m training.v3.head.report`.

Models were chosen on **out-of-fold validation macro-F1 only**. Test sets were scored once.

Groups, as in `v3_phase3_results.md`:
- Theft: Stealing, Shoplifting, Burglary, Robbery.
- Violence: Fighting, Assault, Abuse.
- Fire: Arson, Explosion.

## 4.1 SigLIP zero-shot and text-initialised classifiers (AR, 4 official folds)

**Prompts and zero-shot scoring.** `head/text_prompts.py` holds the prompts: 3 descriptions × 3 templates for each of the 14 classes. They are encoded with SigLIP2-B's text tower; the embeddings are cached in `head/text_embeddings/` and can be rebuilt with `text_prompts encode`. Zero-shot scoring takes the cosine between the mean segment embedding and each class text embedding, multiplied by SigLIP's logit scale.

**How the text-initialised heads work.** They replace the linear classifier with a cosine classifier whose weights are the text embeddings plus a learned offset:
- The offset starts at 0, so the untrained head reproduces zero-shot exactly. Unit tests check this.
- An L2 pull-back term λ‖offset‖² keeps the weights near the text prior. λ = 1.0 was chosen on fold-1 validation from {1, 10, 100}.
- In `text_mil`, the attention-MIL trunk supplies the attention weights and the anomaly score. Class evidence comes from the SigLIP slice of the features, plus a zero-initialised learned correction.

Results, mean ± std over 4 folds:

| run | val macro-F1 (selection) | test acc | test macro-F1 | top-3 | group acc | binary AUC |
|---|---|---|---|---|---|---|
| SigLIP2-B zero-shot (no training) | – | 0.342 ± 0.023 | 0.303 ± 0.023 | 0.601 ± 0.024 | 0.482 ± 0.027 | 0.748 ± 0.087 |
| X-CLIP zero-shot (Phase 3) | – | – | 0.188 | – | – | – |
| b1 linear, SigLIP (Phase 3) | 0.503 ± 0.017 | 0.472 ± 0.067 | 0.460 ± 0.065 | 0.732 ± 0.005 | 0.562 ± 0.037 | 0.980 ± 0.009 |
| b4 MIL, SigLIP (Phase 3) | 0.491 ± 0.018 | 0.481 ± 0.027 | 0.472 ± 0.033 | 0.743 ± 0.016 | 0.560 ± 0.030 | 0.974 ± 0.011 |
| s1 MIL, VideoMAE+SigLIP (Phase 3) | 0.510 ± 0.012 | 0.497 ± 0.022 | 0.493 ± 0.015 | 0.768 ± 0.022 | 0.612 ± 0.024 | 0.965 ± 0.035 |
| t1 text-init linear, SigLIP | **0.515 ± 0.015** | 0.479 ± 0.034 | 0.457 ± 0.037 | 0.749 ± 0.023 | 0.586 ± 0.026 | 0.981 ± 0.018 |
| t2 text-init MIL, SigLIP | 0.505 ± 0.018 | 0.481 ± 0.024 | 0.478 ± 0.025 | 0.738 ± 0.012 | 0.564 ± 0.031 | 0.972 ± 0.019 |
| t2r = t2 with random init (ablation) | 0.484 ± 0.017 | 0.451 ± 0.043 | 0.442 ± 0.041 | 0.704 ± 0.020 | 0.554 ± 0.034 | 0.972 ± 0.017 |
| t3 text-init MIL, VideoMAE+SigLIP | 0.496 ± 0.014 | 0.504 ± 0.041 | 0.496 ± 0.038 | 0.759 ± 0.019 | 0.618 ± 0.017 | 0.977 ± 0.015 |

Findings:
- **SigLIP zero-shot is a real baseline.** It scores 0.303 macro-F1 against 0.188 for X-CLIP. It still confuses Normal with anomaly videos (binary AUC 0.75), and it gets zero F1 on Shooting and Vandalism.
- **Text initialisation helps a little.** t2 beats its random-init twin t2r by about 0.02 on both validation and test. It also beats b4 on validation: 0.505 against 0.491.
- **It does not fix the weak classes.** Assault, Fighting and Shooting stay at F1 0.1–0.36 in every model. Violence→Theft and Shooting→Theft remain the main group confusions. That meets the condition for 4.5, person-centric crops.

**Selection for 4.2, on validation:**
- **Fast app candidate (SigLIP only, MIL, so it keeps the anomaly timeline): t2.** t1 has the highest validation score, but it is a linear head with no per-segment scores.
- **Second candidate: s1.** It beats t3 on validation, 0.510 against 0.496, even though t3 is slightly higher on test.

## 4.2 Segments per video: speed vs accuracy (AR test folds)

The same trained weights were re-scored with 16 or 8 of the 32 cached segments, using `head/eval_segments.py`:
- k = 16 uses indices 1, 3, …, 31.
- k = 8 uses indices 2, 6, …, 30.

| model | segments | test macro-F1 | top-3 | group acc | binary AUC |
|---|---|---|---|---|---|
| t2 | 32 | 0.478 ± 0.025 | 0.738 | 0.564 | 0.972 |
| t2 | 16 | 0.469 ± 0.025 | 0.743 | 0.560 | 0.972 |
| t2 | 8 | 0.467 ± 0.034 | 0.731 | 0.555 | 0.971 |
| s1 | 32 | 0.493 ± 0.015 | 0.768 | 0.612 | 0.965 |
| s1 | 16 | 0.490 ± 0.024 | 0.768 | 0.607 | 0.966 |
| s1 | 8 | 0.481 ± 0.018 | 0.763 | 0.594 | 0.967 |

Using 8 segments instead of 32 costs about 0.01 macro-F1.

## 4.2 Final app models: all non-test data → Anomaly_Test (290 videos, held out)

**Protocol `final`.** Training uses every video with features that is outside Anomaly_Test: 1,102 after purging duplicates, against 936 in the Phase 3 anomaly protocol. Each model is a 4-member ensemble with out-of-fold validation.

Configs: `head/configs/final/app_fast_t2_siglip.yaml` and `app_s1_vs.yaml`. Runs: `runs/app_fast_t2_siglip/` and `runs/app_s1_vs/`. Training took 5 and 7 min on the MX450.

| model | segments | val macro-F1 | acc | macro-F1 | top-3 | group acc | binary AUC | frame AUC |
|---|---|---|---|---|---|---|---|---|
| app_fast_t2_siglip | 32 | 0.470 | 0.655 | 0.317 | 0.824 | 0.710 | 0.966 | 0.817 |
| app_fast_t2_siglip | 16 | | 0.659 | 0.323 | 0.824 | 0.714 | 0.966 | 0.818 |
| app_fast_t2_siglip | 8 | | 0.662 | 0.323 | 0.814 | 0.717 | 0.967 | 0.805 |
| app_s1_vs | 32 | 0.522 | 0.659 | 0.346 | 0.824 | 0.724 | 0.965 | **0.846** |
| app_s1_vs | 16 | | 0.666 | 0.352 | 0.828 | 0.738 | 0.965 | 0.840 |
| app_s1_vs | 8 | | 0.645 | 0.321 | 0.817 | 0.721 | 0.964 | 0.842 |
| Phase 3 anomaly protocol (s1, single model) | 32 | | 0.634 | 0.330 | – | – | – | 0.845 |

- Binary AUC uses 1 − P(Normal) as the anomaly score.
- Frame AUC uses the MIL segment anomaly score; it is the standard UCF-Crime metric.
- Anomaly_Test is 52% Normal (150 of 290 videos), so 14-class accuracy is dominated by Normal. Macro-F1 is noisy because 7 classes have only 2–5 test videos.

Per-class F1 on Anomaly_Test at 32 segments:

| class | support | app_fast_t2_siglip | app_s1_vs |
|---|---|---|---|
| Abuse | 2 | 0.00 | 0.00 |
| Arrest | 5 | 0.25 | 0.18 |
| Arson | 9 | 0.35 | 0.64 |
| Assault | 3 | 0.00 | 0.00 |
| Burglary | 13 | 0.58 | 0.54 |
| Explosion | 21 | 0.44 | 0.55 |
| Fighting | 5 | 0.17 | 0.36 |
| NormalVideos | 150 | 0.92 | 0.91 |
| RoadAccidents | 23 | 0.67 | 0.68 |
| Robbery | 5 | 0.14 | 0.14 |
| Shooting | 23 | 0.08 | 0.08 |
| Shoplifting | 21 | 0.55 | 0.43 |
| Stealing | 5 | 0.18 | 0.21 |
| Vandalism | 5 | 0.11 | 0.12 |

Group recall at 32 segments, with the main confusion:

| group | n | t2 | s1 |
|---|---|---|---|
| Theft | 44 | 0.70 (→ Normal 4) | 0.70 (→ Normal 8) |
| Violence | 10 | 0.40 (→ Theft 4) | 0.40 (→ Theft 4) |
| Fire | 30 | 0.33 (→ Theft 8) | 0.60 (→ RoadAccidents 5) |
| Arrest | 5 | 0.20 | 0.20 |
| Normal | 150 | 0.93 | 0.89 |
| RoadAccidents | 23 | 0.78 | 0.87 |
| Shooting | 23 | **0.04** (→ Theft 8) | **0.04** (→ RoadAccidents 5) |
| Vandalism | 5 | 0.20 | 0.20 |

Findings:
- **Detection is strong for both models:** binary AUC about 0.97, frame AUC 0.82 (t2) and 0.85 (s1).
- **s1 is better on Fire and Fighting.** VideoMAE's motion features help there.
- **t2 is about 3× cheaper to run** and slightly better on Theft and Normal.
- **Shooting is almost never recognised on Anomaly_Test:** 1 of 23, against 0.27 recall on the AR folds. Many of these videos are long and untrimmed, and the shot is short and small in frame. This is the clearest target for 4.5 (person-centric crops) and so400m (4.3).
- **16 segments is the best trade-off.** It matches 32 segments for both models on every metric, frame AUC included.

### Expected local inference time per uploaded video (MX450)

Feature extraction dominates; the heads take milliseconds. Costs per segment: SigLIP2-B about 0.6 s, VideoMAE-B about 1.44 s (Phase 3 §6).

| model | 32 seg | 16 seg | 8 seg |
|---|---|---|---|
| app_fast_t2_siglip (SigLIP2-B only) | ~19 s | ~10 s | ~5 s |
| app_s1_vs (VideoMAE + SigLIP2-B) | ~65 s | ~33 s | ~16 s |

### Reproduce (from `backend/`, venv-v3)

```
python -m training.v3.head.text_prompts encode --backbone siglip
python -m training.v3.head.text_prompts zeroshot --backbone siglip
python -m training.v3.head.train_head --config training/v3/head/configs/study/t2_textmil_siglip.yaml   # also t1, t2r, t3
python -m training.v3.head.eval_segments t2_textmil_siglip s1_mil_vs_h128 --segments 16,8
python -m training.v3.head.train_head --config training/v3/head/configs/final/app_fast_t2_siglip.yaml --exp-name app_fast_t2_siglip
python -m training.v3.head.train_head --config training/v3/head/configs/final/app_s1_vs.yaml --exp-name app_s1_vs
python -m training.v3.head.report app_fast_t2_siglip app_s1_vs --segments 32,16,8
```

## 4.3 SigLIP2-so400m/14-384 features (non-text heads)

**Feature checks.** Kaggle T4×2 produced 2 shards of 725 videos each in 5,445 s, with 0 errors. `features/siglip2_so400m_384/` was checked against `siglip2_base_224`:
- All 1,450 videos are present, one for one.
- Every embedding has shape (32, 1152), fp16, with finite values and no constant embeddings.
- Every file is at revision `e8e487298228002f3d8a82e0cd5c8ea9c567f57f`, the revision pinned in `extract/backbones.py`.
- Frame count, fps, clip positions, segment positions and labels are identical to the base features for all 1,450.

**Heads.** These are the Phase 3 heads with unchanged settings; only the features change. Configs are in `head/configs/study/` and `head/configs/final/`.

| run | head | features | like |
|---|---|---|---|
| q1 | linear | so400m | b1 |
| q2 | attention-MIL | so400m | b4 |
| q3 | attention-MIL | VideoMAE-B + so400m | s1 |

### AR, 4 official folds (mean ± std)

| run | val macro-F1 (selection) | test macro-F1 | top-3 | group acc | binary AUC |
|---|---|---|---|---|---|
| b4 MIL, SigLIP2-B | 0.491 ± 0.018 | 0.472 ± 0.033 | 0.743 | 0.560 | 0.974 |
| t2 text-init MIL, SigLIP2-B | 0.505 ± 0.018 | 0.478 ± 0.025 | 0.738 | 0.564 | 0.972 |
| s1 MIL, VideoMAE + SigLIP2-B | 0.510 ± 0.012 | 0.493 ± 0.015 | 0.768 | 0.612 | 0.965 |
| **q1 linear, so400m** | **0.568 ± 0.005** | **0.521 ± 0.032** | 0.792 | **0.632** | 0.984 |
| **q2 MIL, so400m** | 0.556 ± 0.011 | 0.498 ± 0.022 | 0.799 | 0.601 | 0.979 |
| **q3 MIL, VideoMAE + so400m** | 0.550 ± 0.008 | 0.514 ± 0.021 | **0.804** | 0.622 | **0.985** |

Weak classes, AR test F1 (s1 / q1 / q2 / q3):

| class | s1 | q1 | q2 | q3 |
|---|---|---|---|---|
| Shooting | 0.30 | 0.34 | 0.24 | 0.31 |
| Assault | 0.11 | 0.30 | 0.25 | 0.20 |
| Fighting | 0.33 | 0.27 | 0.26 | 0.33 |
| Abuse | 0.51 | 0.55 | 0.58 | 0.51 |

- **so400m raises validation macro-F1 by 0.04–0.06 for every head type.** That is well beyond the spread between folds.
- **The weak classes barely improve on AR.** Violence→Theft is still the main confusion. Most of the gain is in Stealing, Shoplifting, Normal and Vandalism.
- **Fewer segments cost little.** Moving from 32 to 16 or 8 segments costs at most 0.015 test macro-F1 (q1 at 8 segments); for q2 and q3 the change is within ±0.006.

**Selection for the final protocol, made on AR validation before any Anomaly_Test score:**
- q1 is the best overall.
- q2 is the best head with a per-segment timeline.
- q3 is reported for completeness only.

### Final app models: all non-test data → Anomaly_Test (290 videos, held out)

| model | segments | val macro-F1 | acc | macro-F1 | top-3 | group acc | binary AUC | frame AUC |
|---|---|---|---|---|---|---|---|---|
| app_fast_t2_siglip (4.2) | 32 | 0.470 | 0.655 | 0.317 | 0.824 | 0.710 | 0.966 | 0.817 |
| app_s1_vs (4.2) | 32 | 0.522 | 0.659 | 0.346 | 0.824 | 0.724 | 0.965 | 0.846 |
| app_q1_linear_so400m | 32 | 0.513 | 0.683 | 0.389 | 0.852 | 0.731 | 0.981 | 0.865 |
| app_q1_linear_so400m | 16 | | 0.676 | 0.387 | 0.855 | 0.724 | 0.981 | 0.861 |
| app_q1_linear_so400m | 8 | | 0.669 | 0.375 | 0.848 | 0.721 | 0.981 | 0.858 |
| **app_q2_mil_so400m** | 32 | 0.541 | **0.721** | **0.431** | 0.886 | **0.776** | **0.984** | **0.879** |
| app_q2_mil_so400m | 16 | | 0.717 | 0.418 | 0.872 | 0.772 | 0.984 | 0.873 |
| app_q2_mil_so400m | 8 | | 0.728 | 0.442 | 0.872 | 0.783 | 0.985 | 0.869 |
| app_q3_mil_vs400m | 32 | 0.545 | 0.710 | 0.394 | **0.897** | 0.769 | 0.983 | 0.877 |
| app_q3_mil_vs400m | 16 | | 0.710 | 0.396 | 0.893 | 0.769 | 0.983 | 0.870 |
| app_q3_mil_vs400m | 8 | | 0.697 | 0.386 | 0.886 | 0.762 | 0.982 | 0.871 |

Per-class F1 on Anomaly_Test, at 32 segments:

| class | support | t2 | s1 | q1 | q2 | q3 |
|---|---|---|---|---|---|---|
| Abuse | 2 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Arrest | 5 | 0.25 | 0.18 | 0.31 | 0.55 | 0.36 |
| Arson | 9 | 0.35 | 0.64 | 0.45 | 0.48 | 0.67 |
| Assault | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Burglary | 13 | 0.58 | 0.54 | 0.50 | 0.33 | 0.36 |
| Explosion | 21 | 0.44 | 0.55 | 0.63 | 0.55 | 0.52 |
| Fighting | 5 | 0.17 | 0.36 | 0.18 | 0.73 | 0.60 |
| NormalVideos | 150 | 0.92 | 0.91 | 0.91 | 0.95 | 0.96 |
| RoadAccidents | 23 | 0.67 | 0.68 | 0.82 | 0.77 | 0.75 |
| Robbery | 5 | 0.14 | 0.14 | 0.14 | 0.17 | 0.14 |
| Shooting | 23 | 0.08 | 0.08 | 0.28 | 0.28 | 0.21 |
| Shoplifting | 21 | 0.55 | 0.43 | 0.82 | 0.77 | 0.77 |
| Stealing | 5 | 0.18 | 0.21 | 0.27 | 0.32 | 0.19 |
| Vandalism | 5 | 0.11 | 0.12 | 0.13 | 0.15 | 0.00 |

Group recall at 32 segments (Shooting / Violence / Fire / Normal):

| model | Shooting | Violence | Fire | Normal |
|---|---|---|---|---|
| t2 | 0.04 | 0.40 | 0.33 | 0.93 |
| s1 | 0.04 | 0.40 | 0.60 | 0.89 |
| q1 | 0.17 | 0.50 | 0.60 | 0.83 |
| q2 | 0.17 | 0.50 | 0.63 | 0.95 |
| q3 | 0.13 | 0.40 | 0.53 | 0.95 |

Findings:
- **so400m is the largest single gain so far on the held-out set.** For q2 against s1:
  - macro-F1 0.346 → 0.431
  - top-3 0.824 → 0.886
  - group accuracy 0.724 → 0.776
  - binary AUC 0.965 → 0.984
  - frame AUC 0.846 → 0.879
- **Shooting improves only partly.** Shooting F1 rises from 0.08 to 0.28, but group recall is still only 4 of 23. Assault and Abuse remain 0, with only 3 and 2 test videos.
- **Fighting** reaches 0.73 with q2, but there are only 5 test videos.
- **Selection.** The AR-validation pick for the timeline model, q2, is also the best on Anomaly_Test. The AR "best overall", q1, ranks third there. On the final protocol's own validation, q3 (0.545) and q2 (0.541) are effectively tied, and q1 is clearly lower (0.513).
- **Segments.** For q2, 16 or 8 segments change macro-F1 by −0.013 / +0.011 and frame AUC by −0.006 / −0.010. That is noise at this test size.

### Expected local inference time (MX450, per uploaded video, estimate)

On the Kaggle T4, so400m used 21.7× the GPU time of SigLIP2-B: median 6.76 s against 0.31 s per video, over the same 1,450 videos. These estimates scale the measured MX450 SigLIP2-B time (19 s per 32 segments) by that ratio. VideoMAE adds its measured 46 s per 32 segments. They are **not measured**, because the so400m model has not been downloaded locally. The so400m vision tower in fp16 is about 0.8 GB, so it should fit in 2 GB with a small batch.

| model | 32 seg | 16 seg | 8 seg |
|---|---|---|---|
| t2 (SigLIP2-B only) | ~19 s | ~10 s | ~5 s |
| s1 (VideoMAE + SigLIP2-B) | ~65 s | ~33 s | ~16 s |
| q1 / q2 (so400m only) | ~7 min | ~3.5 min | ~1.7 min |
| q3 (VideoMAE + so400m) | ~8 min | ~4 min | ~2 min |

## 4.3 Deployment: distilling q2 into a fast SigLIP2-B head

**Goal.** Get a head that runs at t2's speed (SigLIP2-B only, with the MIL timeline) by training it to copy `app_q2_mil_so400m`. The teacher is applied to training videos only; Anomaly_Test is never seen by the teacher or by the target-making code.

**Student.** Same architecture as `app_fast_t2_siglip`: a text-initialised MIL head on SigLIP2-B, 4 members, final protocol.

**Loss** (`head/distill.py` plus `train.distill` in `train_head.py`):

(1 − α)·CE(hard label) + α·T²·KL(teacher ‖ student at temperature T = 2) + w_seg·BCE(student segment anomaly, teacher segment anomaly)

The last term copies q2's timeline. The teacher's segment targets are cropped together with the features during augmentation.

**Runs:**

| run | α | w_seg |
|---|---|---|
| d1 | 0.5 | 0.5 |
| d2 | 0.8 | 0.5 |
| d3 | 0.5 | 0 (ablation: no timeline copying) |

**Validation leak, found after the runs.** d1–d3 used `mode: oof`: each training video's target came from the teacher member that held that video out. Those teacher members had trained on the student's own validation videos. Because the partitions are identical, all 3 source teachers of each student member saw its validation set. Their knowledge of those labels reached the student through the soft targets.

As a result, **the student validation scores below are optimistic and are not a fair basis for choosing among d1–d3, or for comparing with t2 and q2.** Anomaly_Test is unaffected. Since then, `distill.py` defaults to `mode: member`: student member m learns only from teacher member m, which never saw student member m's validation videos (checked in code and in a test). d1–d3 are kept, reproducible with `mode: oof`.

### Anomaly_Test (290 videos, held out)

| model | features at inference | val macro-F1 | acc | macro-F1 | top-3 | group acc | binary AUC | frame AUC |
|---|---|---|---|---|---|---|---|---|
| app_fast_t2_siglip | SigLIP2-B | 0.470 | 0.655 | 0.317 | 0.824 | 0.710 | 0.966 | 0.817 |
| app_d1_t2_from_q2 (α 0.5, timeline) | SigLIP2-B | 0.578 ⚠ | 0.652 | 0.330 | 0.810 | 0.703 | 0.966 | 0.845 |
| app_d2_t2_from_q2 (α 0.8, timeline) | SigLIP2-B | 0.591 ⚠ | 0.634 | 0.326 | 0.807 | 0.693 | 0.962 | 0.845 |
| app_d3_t2_from_q2 (α 0.5, no timeline) | SigLIP2-B | 0.576 ⚠ | 0.641 | 0.329 | 0.831 | 0.690 | 0.966 | 0.811 |
| app_q2_mil_so400m (teacher) | so400m | 0.541 | 0.721 | 0.431 | 0.886 | 0.776 | 0.984 | 0.879 |

⚠ = optimistic validation (oof mode, see above).

At 16 and 8 segments the students change by at most ±0.015 macro-F1 (d1 at 8 segments: 0.344), and frame AUC drops by at most 0.018 (d3 at 8 segments).

Findings:
- **The timeline transfers.** Frame AUC rises from 0.817 (t2) to 0.845 with timeline copying (d1, d2). Without it, d3 stays at 0.811.
- **Class accuracy barely transfers.** Macro-F1 goes from 0.317 to 0.326–0.330, and group accuracy is slightly lower (0.69–0.70 against 0.71). Shooting stays at 0–1 of 23. The student is limited by what SigLIP2-B features can separate, not by its labels.
- **Choosing among d1–d3 doesn't matter much.** Their test results are within noise of each other, and their validation is biased. If a distilled model is used, d1 is the natural choice: the plain α = 0.5 design with timeline copying.

### Speed on the MX450, per uploaded video

All students run on SigLIP2-B features only, like t2. Times are scaled from the measured 19 s for 32 segments; the head itself takes milliseconds.

| mode | model | 32 seg | 16 seg | 8 seg |
|---|---|---|---|---|
| fast | t2 or a distilled student | ~19 s | ~10 s | ~5 s |
| accurate (optional) | q2 (so400m), **estimate**, not measured | ~7 min | ~3.5 min | ~1.7 min |
