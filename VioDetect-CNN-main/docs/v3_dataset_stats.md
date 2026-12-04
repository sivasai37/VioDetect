# VioDetect v3 — Dataset Statistics (Phase 1)

Generated 2026-12-04T21:48:18 by `backend/training/v3/data/dataset_stats.py` from `data/manifest.json` (manifest built 2026-12-04T21:48:02).
Sources: videos `mteb/ucf-crime@8d783bb55269300114f9773a3c068b48a4940e4a`, splits `jinmang2/ucf_crime@6ea2a8930c6d625539b74804aa6e895c3c9d7dc5`.

## 1. Inventory

| collection | videos | on_disk | size_gb |
|---|---|---|---|
| anomaly | 950 | 950 | 25.71 |
| event_normal | 50 | 50 | 1.09 |
| test_normal | 150 | 150 | 4.74 |
| train_normal | 300 | 300 | 20.88 |

| status | videos |
|---|---|
| verified | 1450 |

## 2. Videos per class per official split

`anomaly_*` = Anomaly_Detection split (Anomaly_Test is used for binary acc / ROC-AUC / frame-AUC only). `AR k` = Action-Recognition fold k (primary 14-class benchmark).

| index | on_disk | anomaly_train | anomaly_test | AR1 train | AR1 test | AR2 train | AR2 test | AR3 train | AR3 test | AR4 train | AR4 test |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Abuse | 50 | 48 | 2 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Arrest | 50 | 45 | 5 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Arson | 50 | 41 | 9 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Assault | 50 | 47 | 3 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Burglary | 100 | 87 | 13 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Explosion | 50 | 29 | 21 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Fighting | 50 | 45 | 5 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| NormalVideos | 500 | 300 | 150 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| RoadAccidents | 150 | 127 | 23 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Robbery | 150 | 145 | 5 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Shooting | 50 | 27 | 23 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Shoplifting | 50 | 29 | 21 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Stealing | 100 | 95 | 5 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| Vandalism | 50 | 45 | 5 | 38 | 12 | 38 | 12 | 38 | 12 | 38 | 12 |
| TOTAL | 1450 | 1110 | 290 | 532 | 168 | 532 | 168 | 532 | 168 | 532 | 168 |

## 3. Durations (seconds, decodable videos)

| class_name | n | min | median | mean | max | total_h |
|---|---|---|---|---|---|---|
| Abuse | 50 | 10.0 | 89.7 | 129.0 | 949.2 | 1.8 |
| Arrest | 50 | 32.5 | 109.2 | 198.3 | 2102.0 | 2.8 |
| Arson | 50 | 12.9 | 84.4 | 181.3 | 4218.4 | 2.5 |
| Assault | 50 | 4.6 | 59.5 | 86.6 | 539.2 | 1.2 |
| Burglary | 100 | 10.0 | 92.2 | 157.1 | 1620.8 | 4.4 |
| Explosion | 50 | 9.2 | 55.8 | 168.3 | 4730.0 | 2.3 |
| Fighting | 50 | 26.8 | 117.8 | 172.6 | 1054.7 | 2.4 |
| NormalVideos | 500 | 7.0 | 64.4 | 231.6 | 6381.5 | 32.2 |
| RoadAccidents | 150 | 3.5 | 41.7 | 58.0 | 602.0 | 2.4 |
| Robbery | 150 | 9.1 | 65.5 | 93.9 | 509.3 | 3.9 |
| Shooting | 50 | 8.4 | 59.9 | 98.3 | 722.7 | 1.4 |
| Shoplifting | 50 | 14.9 | 92.3 | 216.2 | 2223.3 | 3.0 |
| Stealing | 100 | 13.5 | 106.0 | 155.8 | 727.2 | 4.3 |
| Vandalism | 50 | 14.3 | 64.8 | 98.1 | 419.6 | 1.4 |

| collection | n | median | mean | total_h |
|---|---|---|---|---|
| anomaly | 950 | 70.5 | 127.9 | 33.8 |
| event_normal | 50 | 53.6 | 97.3 | 1.4 |
| test_normal | 150 | 55.6 | 144.2 | 6.0 |
| train_normal | 300 | 80.0 | 297.8 | 24.8 |

## 4. FPS and resolution

| fps | videos |
|---|---|
| 25 | 5 |
| 30 | 1445 |

| resolution | videos |
|---|---|
| 320x240 | 1450 |

## 5. Corrupted, missing, duplicate files

* Undecodable / failed probe: **0**
* Missing (not on disk): **0**
* Official split entries with no video: **0**
* Byte-identical duplicates (SHA-256): **55** — `test_normal__Normal_Videos_015_x264` = `event_normal__Normal_Videos_015_x264`, `test_normal__Normal_Videos_050_x264` = `event_normal__Normal_Videos_050_x264`, `test_normal__Normal_Videos_100_x264` = `event_normal__Normal_Videos_100_x264`, `test_normal__Normal_Videos_129_x264` = `event_normal__Normal_Videos_129_x264`, `test_normal__Normal_Videos_150_x264` = `event_normal__Normal_Videos_150_x264`, `test_normal__Normal_Videos_246_x264` = `event_normal__Normal_Videos_246_x264`, `test_normal__Normal_Videos_247_x264` = `event_normal__Normal_Videos_247_x264`, `test_normal__Normal_Videos_248_x264` = `event_normal__Normal_Videos_248_x264`, `test_normal__Normal_Videos_251_x264` = `event_normal__Normal_Videos_251_x264`, `test_normal__Normal_Videos_289_x264` = `event_normal__Normal_Videos_289_x264`, `test_normal__Normal_Videos_310_x264` = `event_normal__Normal_Videos_310_x264`, `test_normal__Normal_Videos_312_x264` = `event_normal__Normal_Videos_312_x264`, `test_normal__Normal_Videos_317_x264` = `event_normal__Normal_Videos_317_x264`, `test_normal__Normal_Videos_345_x264` = `event_normal__Normal_Videos_345_x264`, `test_normal__Normal_Videos_352_x264` = `event_normal__Normal_Videos_352_x264`, `test_normal__Normal_Videos_360_x264` = `event_normal__Normal_Videos_360_x264`, `test_normal__Normal_Videos_365_x264` = `event_normal__Normal_Videos_365_x264`, `test_normal__Normal_Videos_401_x264` = `event_normal__Normal_Videos_401_x264`, `test_normal__Normal_Videos_417_x264` = `event_normal__Normal_Videos_417_x264`, `test_normal__Normal_Videos_439_x264` = `event_normal__Normal_Videos_439_x264`, `test_normal__Normal_Videos_452_x264` = `event_normal__Normal_Videos_452_x264`, `test_normal__Normal_Videos_453_x264` = `event_normal__Normal_Videos_453_x264`, `test_normal__Normal_Videos_478_x264` = `event_normal__Normal_Videos_478_x264`, `test_normal__Normal_Videos_576_x264` = `event_normal__Normal_Videos_576_x264`, `test_normal__Normal_Videos_597_x264` = `event_normal__Normal_Videos_597_x264`, `test_normal__Normal_Videos_603_x264` = `event_normal__Normal_Videos_603_x264`, `test_normal__Normal_Videos_606_x264` = `event_normal__Normal_Videos_606_x264`, `test_normal__Normal_Videos_621_x264` = `event_normal__Normal_Videos_621_x264`, `test_normal__Normal_Videos_634_x264` = `event_normal__Normal_Videos_634_x264`, `test_normal__Normal_Videos_641_x264` = `event_normal__Normal_Videos_641_x264`, `test_normal__Normal_Videos_656_x264` = `event_normal__Normal_Videos_656_x264`, `test_normal__Normal_Videos_696_x264` = `event_normal__Normal_Videos_696_x264`, `test_normal__Normal_Videos_704_x264` = `event_normal__Normal_Videos_704_x264`, `test_normal__Normal_Videos_722_x264` = `event_normal__Normal_Videos_722_x264`, `test_normal__Normal_Videos_745_x264` = `event_normal__Normal_Videos_745_x264`, `test_normal__Normal_Videos_758_x264` = `event_normal__Normal_Videos_758_x264`, `test_normal__Normal_Videos_781_x264` = `event_normal__Normal_Videos_781_x264`, `test_normal__Normal_Videos_798_x264` = `event_normal__Normal_Videos_798_x264`, `test_normal__Normal_Videos_801_x264` = `event_normal__Normal_Videos_801_x264`, `test_normal__Normal_Videos_828_x264` = `event_normal__Normal_Videos_828_x264`, `test_normal__Normal_Videos_831_x264` = `event_normal__Normal_Videos_831_x264`, `test_normal__Normal_Videos_877_x264` = `event_normal__Normal_Videos_877_x264`, `test_normal__Normal_Videos_881_x264` = `event_normal__Normal_Videos_881_x264`, `test_normal__Normal_Videos_885_x264` = `event_normal__Normal_Videos_885_x264`, `test_normal__Normal_Videos_892_x264` = `event_normal__Normal_Videos_892_x264`, `test_normal__Normal_Videos_905_x264` = `event_normal__Normal_Videos_905_x264`, `test_normal__Normal_Videos_912_x264` = `event_normal__Normal_Videos_912_x264`, `test_normal__Normal_Videos_913_x264` = `event_normal__Normal_Videos_913_x264`, `test_normal__Normal_Videos_914_x264` = `event_normal__Normal_Videos_914_x264`, `test_normal__Normal_Videos_929_x264` = `event_normal__Normal_Videos_929_x264`, `test_normal__Normal_Videos_937_x264` = `test_normal__Normal_Videos_936_x264`, `train_normal__Normal_Videos221_x264` = `event_normal__Normal_Videos_597_x264`, `train_normal__Normal_Videos579_x264` = `train_normal__Normal_Videos035_x264`, `train_normal__Normal_Videos654_x264` = `test_normal__Normal_Videos_894_x264`, `Robbery138_x264` = `Assault050_x264`

## 6. Leakage cross-checks

* Videos in both train and test of the same AR fold: {1: 0, 2: 0, 3: 0, 4: 0}
* AR videos: 700; of these also in Anomaly_Test: 121 (AR test-fold videos in Anomaly_Test: 119). The two official protocols overlap, so each protocol trains its own head; the deployed model excludes all Anomaly_Test videos.
* V2 Dataset videos matched by SHA-256: 656. V2 videos that are in Anomaly_Test:

| v2_split | videos |
|---|---|
| test | 10 |
| train | 40 |
| validation | 13 |

Leaked IDs per V2 split (excluded from any V2-vs-V3 comparison on Anomaly_Test):

* **test** (10): `Arrest007_x264`, `Burglary018_x264`, `Explosion007_x264`, `Explosion011_x264`, `Fighting018_x264`, `RoadAccidents017_x264`, `Shooting004_x264`, `Shooting008_x264`, `Shoplifting004_x264`, `Vandalism015_x264`
* **train** (40): `Arrest001_x264`, `Arson007_x264`, `Arson009_x264`, `Arson011_x264`, `Arson016_x264`, `Arson018_x264`, `Assault006_x264`, `Assault011_x264`, `Burglary005_x264`, `Explosion002_x264`, `Explosion004_x264`, `Explosion008_x264`, `Explosion010_x264`, `Explosion013_x264`, `RoadAccidents002_x264`, `RoadAccidents004_x264`, `RoadAccidents009_x264`, `RoadAccidents010_x264`, `RoadAccidents012_x264`, `RoadAccidents016_x264`, `RoadAccidents019_x264`, `RoadAccidents020_x264`, `Shooting002_x264`, `Shooting007_x264`, `Shooting010_x264`, `Shooting013_x264`, `Shooting015_x264`, `Shooting018_x264`, `Shooting019_x264`, `Shooting021_x264`, `Shoplifting001_x264`, `Shoplifting005_x264`, `Shoplifting007_x264`, `Shoplifting015_x264`, `Shoplifting016_x264`, `Shoplifting017_x264`, `Shoplifting020_x264`, `Shoplifting021_x264`, `Vandalism007_x264`, `Vandalism017_x264`
* **validation** (13): `Arson010_x264`, `Assault010_x264`, `Burglary017_x264`, `Explosion016_x264`, `Explosion017_x264`, `Explosion020_x264`, `Fighting003_x264`, `RoadAccidents001_x264`, `RoadAccidents011_x264`, `Shooting011_x264`, `Shoplifting010_x264`, `Shoplifting022_x264`, `Stealing019_x264`

* Old 43-video V2 test set matched: 43; of these in Anomaly_Test: 10.

## 7. How small is the crime window? (Anomaly_Test temporal annotations)

Fraction of frames inside the annotated anomalous interval(s), per crime video. This is the weak-label (MIL) problem in numbers: uniformly sampled frames mostly miss the event.

| class_name | n | median | mean | min | max |
|---|---|---|---|---|---|
| Abuse | 2 | 0.055 | 0.055 | 0.054 | 0.056 |
| Arrest | 5 | 0.197 | 0.259 | 0.127 | 0.579 |
| Arson | 9 | 0.393 | 0.33 | 0.058 | 0.679 |
| Assault | 3 | 0.256 | 0.391 | 0.063 | 0.854 |
| Burglary | 13 | 0.215 | 0.284 | 0.043 | 0.735 |
| Explosion | 21 | 0.136 | 0.164 | 0.018 | 0.63 |
| Fighting | 5 | 0.366 | 0.336 | 0.245 | 0.414 |
| RoadAccidents | 23 | 0.087 | 0.126 | 0.019 | 0.394 |
| Robbery | 5 | 0.341 | 0.414 | 0.101 | 0.828 |
| Shooting | 23 | 0.109 | 0.159 | 0.01 | 0.503 |
| Shoplifting | 21 | 0.107 | 0.135 | 0.01 | 0.472 |
| Stealing | 5 | 0.283 | 0.305 | 0.049 | 0.619 |
| Vandalism | 5 | 0.23 | 0.224 | 0.094 | 0.446 |

Overall: {'count': 140.0, 'mean': 0.203, 'std': 0.174, 'min': 0.01, '25%': 0.079, '50%': 0.142, '75%': 0.284, 'max': 0.854}
