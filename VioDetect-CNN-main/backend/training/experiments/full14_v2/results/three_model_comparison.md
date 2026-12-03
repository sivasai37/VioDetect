# 3-Way Model Comparison Report

- **Test Dataset:** backend\training\experiments\full14_v2\dataset\test
- **Total Frames:** 1260

## Overall Metrics

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 |
|---|---|---|---|---|
| Baseline | 0.5635 | 0.5696 | 0.5635 | 0.5218 |
| Full14_v1 | 0.6222 | 0.5922 | 0.6222 | 0.5828 |
| Full14_v2 | 0.5817 | 0.5684 | 0.5817 | 0.5493 |

## Per-Class F1-Score Comparison

| Class | Baseline F1 | Full14_v1 F1 | Full14_v2 F1 | Best Model |
|---|---|---|---|---|
| Abuse | 0.8663 | 0.8646 | 0.8280 | **Baseline** |
| Arrest | 0.6941 | 0.7273 | 0.7179 | **Full14_v1** |
| Arson | 0.5769 | 0.7149 | 0.6176 | **Full14_v1** |
| Assault | 0.6824 | 0.7444 | 0.6900 | **Full14_v1** |
| Burglary | 0.6122 | 0.7066 | 0.7284 | **Full14_v2** |
| Explosion | 0.0000 | 0.0000 | 0.0000 | **None** |
| Fighting | 0.4328 | 0.4962 | 0.4110 | **Full14_v1** |
| NormalVideos | 0.5224 | 0.7265 | 0.5495 | **Full14_v1** |
| RoadAccidents | 0.5000 | 0.5537 | 0.5140 | **Full14_v1** |
| Robbery | 0.6124 | 0.5608 | 0.6029 | **Baseline** |
| Shooting | 0.1951 | 0.3472 | 0.3586 | **Full14_v2** |
| Shoplifting | 0.2308 | 0.3360 | 0.3158 | **Full14_v1** |
| Stealing | 0.7258 | 0.7946 | 0.7773 | **Full14_v1** |
| Vandalism | 0.6545 | 0.5865 | 0.5787 | **Baseline** |

## Key Confusion Pairs Analysis

| True Class -> Predicted Class | Baseline Count | Full14_v1 Count | Full14_v2 Count |
|---|---|---|---|
| NormalVideos -> RoadAccidents | 20 | 1 | 29 |
| RoadAccidents -> NormalVideos | 2 | 0 | 0 |
| Explosion -> Arson | 7 | 27 | 23 |
| Arson -> Explosion | 0 | 0 | 0 |
| Fighting -> Assault | 3 | 3 | 9 |
| Assault -> Fighting | 6 | 2 | 4 |
| Shooting -> Explosion | 0 | 0 | 0 |
| Explosion -> Shooting | 0 | 0 | 0 |
