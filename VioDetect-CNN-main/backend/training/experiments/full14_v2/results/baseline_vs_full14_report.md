# Baseline vs Full14_v1 Evaluation Report

- **Test Dataset:** backend\training\experiments\full14_v2\dataset\test
- **Total Frames:** 1260

## Overall Metrics

| Metric | Baseline | Candidate | Difference (Cand - Base) |
|---|---|---|---|
| Overall Accuracy | 0.5635 | 0.5817 | +0.0183 |
| Macro Precision | 0.5696 | 0.5684 | -0.0012 |
| Macro Recall | 0.5635 | 0.5817 | +0.0183 |
| Macro F1 | 0.5218 | 0.5493 | +0.0274 |

## Per-Class F1-Score

| Class | Support | Baseline | Candidate | Difference |
|---|---|---|---|---|
| Abuse | 90 | 0.8663 | 0.8280 | -0.0384 |
| Arrest | 90 | 0.6941 | 0.7179 | +0.0238 |
| Arson | 90 | 0.5769 | 0.6176 | +0.0407 |
| Assault | 90 | 0.6824 | 0.6900 | +0.0076 |
| Burglary | 90 | 0.6122 | 0.7284 | +0.1162 |
| Explosion | 90 | 0.0000 | 0.0000 | +0.0000 |
| Fighting | 90 | 0.4328 | 0.4110 | -0.0219 |
| NormalVideos | 90 | 0.5224 | 0.5495 | +0.0272 |
| RoadAccidents | 90 | 0.5000 | 0.5140 | +0.0140 |
| Robbery | 90 | 0.6124 | 0.6029 | -0.0095 |
| Shooting | 90 | 0.1951 | 0.3586 | +0.1635 |
| Shoplifting | 90 | 0.2308 | 0.3158 | +0.0850 |
| Stealing | 90 | 0.7258 | 0.7773 | +0.0515 |
| Vandalism | 90 | 0.6545 | 0.5787 | -0.0759 |

## Key Confusion Pairs Analysis

| True Class | Predicted Class | Baseline Count | Candidate Count | Difference |
|---|---|---|---|---|
| NormalVideos | RoadAccidents | 20 | 29 | +9 |
| RoadAccidents | NormalVideos | 2 | 0 | -2 |
| Explosion | Arson | 7 | 23 | +16 |
| Arson | Explosion | 0 | 0 | +0 |
| Fighting | Assault | 3 | 9 | +6 |
| Assault | Fighting | 6 | 4 | -2 |
| Shooting | Explosion | 0 | 0 | +0 |
| Explosion | Shooting | 0 | 0 | +0 |
