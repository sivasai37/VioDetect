# Baseline vs Full14_v1 Evaluation Report

- **Test Dataset:** backend\training\experiments\full14_v1\dataset\test
- **Total Frames:** 430

## Overall Metrics

| Metric | Baseline | Candidate | Difference (Cand - Base) |
|---|---|---|---|
| Overall Accuracy | 0.5512 | 0.5791 | +0.0279 |
| Macro Precision | 0.5285 | 0.5592 | +0.0307 |
| Macro Recall | 0.5458 | 0.5780 | +0.0321 |
| Macro F1 | 0.5090 | 0.5484 | +0.0394 |

## Per-Class F1-Score

| Class | Support | Baseline | Candidate | Difference |
|---|---|---|---|---|
| Abuse | 30 | 0.8387 | 0.8125 | -0.0262 |
| Arrest | 30 | 0.6557 | 0.6923 | +0.0366 |
| Arson | 30 | 0.5600 | 0.6400 | +0.0800 |
| Assault | 30 | 0.6786 | 0.7500 | +0.0714 |
| Burglary | 30 | 0.6154 | 0.7143 | +0.0989 |
| Explosion | 30 | 0.0000 | 0.0000 | +0.0000 |
| Fighting | 30 | 0.3636 | 0.4878 | +0.1242 |
| NormalVideos | 40 | 0.5794 | 0.5747 | -0.0047 |
| RoadAccidents | 30 | 0.4500 | 0.4839 | +0.0339 |
| Robbery | 30 | 0.5977 | 0.5455 | -0.0522 |
| Shooting | 30 | 0.1429 | 0.3077 | +0.1648 |
| Shoplifting | 30 | 0.2051 | 0.2800 | +0.0749 |
| Stealing | 30 | 0.7595 | 0.7895 | +0.0300 |
| Vandalism | 30 | 0.6792 | 0.6000 | -0.0792 |

## Key Confusion Pairs Analysis

| True Class | Predicted Class | Baseline Count | Candidate Count | Difference |
|---|---|---|---|---|
| NormalVideos | RoadAccidents | 3 | 4 | +1 |
| RoadAccidents | NormalVideos | 0 | 0 | +0 |
| Explosion | Arson | 2 | 9 | +7 |
| Arson | Explosion | 0 | 0 | +0 |
| Fighting | Assault | 1 | 1 | +0 |
| Assault | Fighting | 2 | 0 | -2 |
| Shooting | Explosion | 0 | 0 | +0 |
| Explosion | Shooting | 0 | 0 | +0 |
