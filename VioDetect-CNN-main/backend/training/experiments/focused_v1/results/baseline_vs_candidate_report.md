# Baseline vs Candidate Evaluation Report

- **Test Dataset:** backend\training\experiments\focused_v1\dataset\test
- **Total Frames:** 160

## Overall Metrics

| Metric | Baseline | Candidate | Difference (Cand - Base) |
|---|---|---|---|
| Accuracy | 0.6062 | 0.8063 | +0.2000 |
| Macro F1 | 0.6516 | 0.8035 | +0.1519 |

## Per-Class F1-Score

| Class | Support | Baseline | Candidate | Difference |
|---|---|---|---|---|
| Explosion | 30 | 0.6222 | 0.7667 | +0.1444 |
| Fighting | 30 | 0.7755 | 0.7500 | -0.0255 |
| NormalVideos | 40 | 0.8250 | 0.8406 | +0.0156 |
| RoadAccidents | 30 | 0.6761 | 0.7647 | +0.0886 |
| Shooting | 30 | 0.3590 | 0.8955 | +0.5365 |

## Analysis of NormalVideos False Positives

- Baseline classified NormalVideos as RoadAccidents: **1 times**
- Candidate classified NormalVideos as RoadAccidents: **6 times**
