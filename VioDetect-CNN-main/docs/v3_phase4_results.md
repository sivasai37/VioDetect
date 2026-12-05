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
