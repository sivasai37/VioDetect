# v3 per-class results on Anomaly_Test (both modes)

Made 2026-12-18 from the **saved** test predictions; no new GPU run. The script is `backend/inference/per_class_results.py`; to re-run it:

```
cd backend
venv-v3\Scripts\python -m inference.per_class_results
```

**Data:**
- **Test set:** UCF-Crime Anomaly_Test, 290 videos (140 from 13 crime classes, 150 normal).
- **Fast mode:** `app_fast_t2_siglip/final/predictions_16seg.csv`, 16 segments.
- **Accurate mode:** `app_q2_mil_so400m/final/predictions_8seg.csv`, 8 segments.

**Method:**
- The script applies the backend's own temperature, three-tier `decide` thresholds (from the bundle manifests) and binary thresholds.
- The binary thresholds were chosen on validation, at target recall 0.95: fast 0.7067, accurate 0.7530.

**Check against the official test scores:**

| mode | crime videos flagged | false alarms |
|---|---|---|
| fast | 129/140 = 0.921 | 15/150 = 0.100 |
| accurate | 131/140 = 0.936 | 10/150 = 0.067 |

Both match the official scores in `binary_16seg.json` and `binary_8seg.json`.

## Columns
- **flag:** flagged as crime by the binary decision (`1 − calibrated p(NormalVideos)` ≥ threshold). For NormalVideos this is the number of **false alarms**.
- **top-1 / top-3:** the true class is the highest-probability class, or among the 3 highest.
- **Accurate class (ok):** how many times accurate mode answered with a single class, and in brackets how many of those were the true class.
- **Accurate group:** how many times it answered with a group of classes. This column does not check whether the group contains the true class.
- **Accurate uncertain:** how many times it gave neither a class nor a group.
- Fast mode has no three-tier answer: it shows only the top 3.

## Table

| class | n | Fast flag | Fast top-1 | Fast top-3 | Acc flag | Acc top-1 | Acc top-3 | Acc class (ok) | Acc group | Acc uncertain |
|---|---|---|---|---|---|---|---|---|---|---|
| Abuse | 2 | 2 | 0 | 1 | 2 | 0 | 1 | 0 (0) | 0 | 2 |
| Arrest | 5 | 5 | 1 | 4 | 5 | 3 | 5 | 2 (1) | 0 | 3 |
| Arson | 9 | 9 | 3 | 6 | 8 | 6 | 7 | 3 (3) | 2 | 4 |
| Assault | 3 | 3 | 0 | 0 | 3 | 0 | 0 | 0 (0) | 2 | 1 |
| Burglary | 13 | 13 | 8 | 10 | 13 | 5 | 7 | 2 (2) | 0 | 11 |
| Explosion | 21 | 17 | 6 | 12 | 21 | 9 | 15 | 7 (5) | 4 | 10 |
| Fighting | 5 | 5 | 1 | 3 | 5 | 4 | 5 | 1 (0) | 3 | 1 |
| RoadAccidents | 23 | 22 | 18 | 23 | 21 | 17 | 21 | 5 (5) | 3 | 15 |
| Robbery | 5 | 4 | 2 | 3 | 4 | 2 | 2 | 2 (0) | 1 | 2 |
| Shooting | 23 | 21 | 1 | 6 | 22 | 5 | 13 | 1 (0) | 1 | 21 |
| Shoplifting | 21 | 18 | 8 | 19 | 17 | 12 | 21 | 8 (7) | 4 | 9 |
| Stealing | 5 | 5 | 2 | 5 | 5 | 3 | 4 | 2 (2) | 2 | 1 |
| Vandalism | 5 | 5 | 1 | 3 | 5 | 1 | 4 | 0 (0) | 1 | 4 |
| **NormalVideos** | 150 | **15 false alarms** | 140 | 144 | **10 false alarms** | 144 | 148 | 84 (84) | 7 | 59 |
| **All 13 crime classes** | 140 | 129 (92%) | 51 (36%) | 95 (68%) | 131 (94%) | 67 (48%) | 105 (75%) | 33 (25 ok) | 26 | 81 |

## Strong
- **Detecting that something is wrong works for almost every class.**
  - Every video of Abuse, Arrest, Assault, Burglary, Fighting, Stealing and Vandalism was flagged in both modes.
  - Accurate mode also flagged all 21 Explosion videos.
- **RoadAccidents is the best-named class:** fast mode had it as top-1 for 18 of 23 and in the top 3 for all 23.
- **Shoplifting** is in the top 3 for all 21 videos in accurate mode, and 19 of 21 in fast mode.
- **Arson** (accurate, top-1 6 of 9) and **Burglary** (fast, top-1 8 of 13) are reasonable.
- **Normal videos** are mostly recognised: 140 of 150 in fast mode, 144 of 150 in accurate mode.
- **When accurate mode commits to a class, it is usually right:** 25 of 33 for crime videos, 84 of 84 for normal ones.

## Weak
- **Shooting:** almost always flagged (21–22 of 23) but rarely named. Fast mode had it as top-1 once in 23, and accurate mode answered "uncertain" for 21 of 23.
- **Assault:** never named correctly, not even in the top 3, in either mode (0 of 3).
- **Abuse** (top-1 0 of 2) and **Vandalism** (1 of 5) are almost never named first.
- **Explosion in fast mode:** 4 of 21 were not flagged at all.
- **Accurate mode's wrong class answers** are in Explosion (2), Robbery (2), Arrest, Fighting and Shooting (1 each).
- **Burglary:** accurate mode has a worse top-1 than fast mode (5 vs 8) and answers "uncertain" for 11 of 13.

In short, the system reliably says that *something criminal is happening* (92–94% of crime videos flagged), and is much less reliable at saying *which* crime (top-1 36–48%).

## Caveat: small samples
- Most classes have only 2–9 test videos, so their per-class numbers are rough: one video moves a rate by 11–50 percentage points.
- Only Explosion, RoadAccidents, Shooting and Shoplifting (21–23 videos each) give a fairly reliable per-class picture.
- The overall figures (140 crime and 150 normal videos), together with the validation results, remain the main evidence.
