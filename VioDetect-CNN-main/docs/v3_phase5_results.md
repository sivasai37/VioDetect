# VioDetect v3 — Phase 5 results: app output and weak classes

Status: 2026-12-06 (person crops added 16:10). Numbers come from run folders under `backend/training/v3/runs/` (`summary.json`, `predictions*.csv`, `calibration*.json`), produced with `head/report.py` and `head/calibrate.py`.

As in every phase:
- Choices are made on **validation only**.
- The AR test folds and Anomaly_Test are scored once, after the choice.
- Anomaly_Test is used only as a final check.

Approved order (2026-12-05):
1. (e) calibrated top-3 output with an "uncertain" answer, and (d) a group → class head.
2. (b) person-centric crops (Kaggle).
3. (a) RWF-2000 + CCTV-Fights, only after (b).

(c) weapon detector and XD-Violence are skipped for now.

Groups (`head/groups.py`, shared by every script):
- Theft = Stealing, Shoplifting, Burglary, Robbery
- Violence = Fighting, Assault, Abuse
- Fire = Arson, Explosion
- every other class is its own group

## (d) Group → class head

**Design.** `head/hier.py` wraps any head and is switched on with `model: {hier: true}`.
- The head keeps its class logits and everything else (attention, MIL anomaly timeline).
- A linear layer on the pooled video vector predicts the group.
- The output is log p(c) = log p(group(c)) + log p(c | group(c)), with the within-group softmax over the head's class logits.
- Cross-entropy is therefore −log p(group) − log p(class | group), so Fighting, Assault and Abuse only compete with each other once "Violence" is decided.
- Tests check that the class probabilities add up to the group probabilities, that singleton groups work, and that a checkpoint trains and reloads.

**AR, 4 official folds** (mean ± std; selection = validation macro-F1):

| run | val macro-F1 | test macro-F1 | top-3 | group acc | binary AUC |
|---|---|---|---|---|---|
| t2 text-init MIL, SigLIP2-B | **0.505 ± 0.018** | 0.478 ± 0.025 | 0.738 | 0.564 | 0.972 |
| h2 = t2 + group head | 0.492 ± 0.026 | 0.456 ± 0.035 | 0.729 | 0.542 | 0.961 |
| q2 MIL, so400m | **0.556 ± 0.011** | 0.498 ± 0.022 | 0.799 | 0.601 | 0.979 |
| h1 = q2 + group head | 0.554 ± 0.005 | 0.498 ± 0.022 | 0.777 | 0.618 | 0.977 |

**Decision: keep the flat heads.**
- The group head does not improve validation macro-F1: a tie for q2 (0.554 against 0.556) and worse for t2 (0.492 against 0.505).
- h1's slightly higher test group accuracy (+0.017) and Shooting F1 (0.30 against 0.24) are test numbers, so they were not used for the choice.
- The group fallback in (e) works without it: group probability = the sum of the class probabilities.

## (e) App output: top-3, calibrated confidence, "uncertain" with a group fallback

**Method** (`head/calibrate.py`). Everything is fitted on **out-of-fold validation** predictions, which `head/oof.py` rebuilds from the member checkpoints. It is then applied unchanged to the test videos.

1. **Temperature scaling:** one scalar T that minimises validation NLL.
2. **Three tiers per video,** using the calibrated class probabilities p and group probabilities P(g) = Σ p over g:
   - **class** if max p ≥ τ_class, e.g. "Fighting (82%)"
   - else **group** if max P(g) ≥ τ_group, e.g. "Violence (Fighting / Assault?)"
   - else **uncertain**, shown with the top-3
3. **Thresholds.** τ is the lowest value whose validation precision reaches the target (60%, 70% or 80%; same target for both tiers). Each target is a separate operating point, and the product owner picks one.

**Known limitation.**
- Each validation video is scored by **one** ensemble member: the one that did not train on it. Test videos get the **mean of 4 members**, which is less confident.
- So validation-fitted thresholds answer less often on test, at higher precision than the target. That is the safe direction.
- The fitted temperature corrects single-member overconfidence. Applied to the ensemble, it did not improve test calibration on AR.
- This was not corrected with test data.

### AR, 4 folds (test; thresholds and T fitted on each fold's validation)

| model | target | test: class answers (precision) | test: group answers (precision) | test: uncertain (top-3 hit) | test: confidently wrong |
|---|---|---|---|---|---|
| t2 | 0.70 | 20% (83%) | 21% (77%) | 58% (66%) | 9% |
| t2 | 0.80 | 7% (94%) | 12% (86%) | 81% (69%) | 3% |
| q2 | 0.70 | 45% (72%) | 17% (75%) | 38% (72%) | 17% |
| q2 | 0.80 | 21% (88%) | 17% (76%) | 62% (73%) | 7% |

Temperature: t2 1.25, q2 1.06. Test ECE raw → calibrated: t2 0.095 → 0.112, q2 0.081 → 0.099.

Weak classes, AR test at the 0.80 target, 48 videos each, summed over the folds. Each cell reads class-correct / group-correct / uncertain (of which top-3 hit) / confidently wrong:

| model | Shooting | Assault | Fighting | Abuse |
|---|---|---|---|---|
| t2 | 0 / 1 / 42 (26) / 5 | 0 / 3 / 45 (24) / 0 | 0 / 7 / 39 (25) / 2 | 6 / 4 / 37 (20) / 1 |
| q2 | 0 / 2 / 36 (23) / 10 | 1 / 9 / 36 (15) / 2 | 0 / 12 / 29 (18) / 7 | 14 / 4 / 26 (17) / 4 |

### Final check: Anomaly_Test (290 videos; fitted on the final protocol's validation)

| model | target | class answers (precision) | group answers (precision) | uncertain (top-3 hit) | confidently wrong |
|---|---|---|---|---|---|
| app_q2_mil_so400m, 32 seg | 0.70 | 83% (81%) | 6% (35%) | 11% (71%) | 19% |
| app_q2_mil_so400m, 32 seg | 0.80 | 44% (94%) | 10% (75%) | 47% (83%) | **5%** |
| app_q2_mil_so400m, **8 seg** | 0.80 | 40% (93%) | 10% (83%) | 49% (80%) | **4%** |
| app_fast_t2_siglip | 0.70 | 0% | 89% (75%) | 11% (65%) | 22% |
| app_fast_t2_siglip | 0.80 | 0% | 0% | 100% (82%) | 0% |

Anomaly_Test is 52% Normal, so class answers on it are mostly confident Normals.

Weak classes on Anomaly_Test, q2 at 0.80, using the same reading:
- Shooting (23): 0 / 0 / 20 (13) / 3
- Fighting (5): 0 / 3 / 1 (1) / 1
- Assault (3): 0 / 1 / 1 (0) / 1
- Abuse (2): 0 / 0 / 2 (1) / 0

**Findings:**
- **q2's confidence is useful.** At the 0.80 target it answers about half of the held-out videos with a class at 93–94% precision, and is confidently wrong on only 4–5%. 8 segments behaves the same as 32. Recommended "accurate mode" output: **q2, 8 segments, target 0.80.**
- **t2's confidence is not usable on the final protocol.** Its validation precision only reaches 70–80% in a tiny top slice, so the thresholds degenerate: either almost everything becomes a group answer, or everything becomes "uncertain". For the fast mode, show **top-3 with no confident class claim**. Top-3 contains the true class for 82% of Anomaly_Test videos.
- **Weak classes end up mostly as "uncertain",** rather than as confident wrong answers. That is the intended behaviour, and it is also the measure of what (b) and (a) need to fix.

### Reproduce (from `backend/`, venv-v3)

```
python -m training.v3.head.train_head --config training/v3/head/configs/study/h1_mil_so400m_hier.yaml
python -m training.v3.head.train_head --config training/v3/head/configs/study/h2_textmil_siglip_hier.yaml
python -m training.v3.head.report t2_textmil_siglip h2_textmil_siglip_hier q2_mil_so400m h1_mil_so400m_hier --subdir "fold*"
python -m training.v3.head.calibrate t2_textmil_siglip q2_mil_so400m --subdir "fold*"
python -m training.v3.head.calibrate app_fast_t2_siglip app_q2_mil_so400m --subdir final
python -m training.v3.head.calibrate app_q2_mil_so400m --subdir final --segments 8
```

---

## (b) Person-centric crops

### Feature check (`extract/verify_person.py` → `features/_verify_person.json`)

Kaggle full run `20261206_080436`, 2 shards × 725 videos, T4 x2. Shard wall time: 2,675 s and 2,573 s.

- **Coverage:** 1,450 videos. The shards don't overlap and have no `status != ok` rows in the extraction logs. Each video in `siglip2_base_224` appears exactly once.
- **Contract:** every file has SigLIP2-B `75de2d55…`, RT-DETR R50 `457857ce…` (Apache-2.0), person threshold 0.5, margin 0.15, min side 0.25 and extractor v3.0.
- **Content:** shapes are emb [32, 768] fp16, person_boxes [32, 4, 4] and n_persons [32, 4]. There are no NaN/Inf or constant embeddings, and all boxes lie inside [0, 1].
- **Sampling:** num_frames, fps, stride, segment_bounds and clip_idx are **identical** to `siglip2_base_224` for all 1,450 videos.
- **Fallback:** 12,627 segments had no person in any of their 4 frames, so whole frames were encoded. These match `siglip2_base_224` closely: cosine median 0.996, 1st percentile 0.979, min 0.949. The small gap is the different resize path. Segments with a person differ more: cosine median 0.951, 1st percentile 0.746. That is the new information the crops add.

Share of frames with a person (threshold 0.5), with the per-video median and the count of videos under 25%:

| class | videos | frames with person | video median | videos < 25% |
|---|---|---|---|---|
| Shoplifting | 50 | 84.9% | 91.4% | 0 |
| Assault | 50 | 83.8% | 89.8% | 2 |
| Fighting | 50 | 83.2% | 93.8% | 2 |
| Robbery | 150 | 76.3% | 83.6% | 3 |
| Arrest | 50 | 75.3% | 87.5% | 5 |
| Abuse | 50 | 73.5% | 81.2% | 3 |
| NormalVideos | 500 | 72.8% | 93.0% | 80 |
| Shooting | 50 | 62.2% | 60.2% | 5 |
| Vandalism | 50 | 56.9% | 62.5% | 10 |
| Burglary | 100 | 48.7% | 44.5% | 22 |
| RoadAccidents | 150 | 47.6% | 52.3% | 52 |
| Stealing | 100 | 44.3% | 39.8% | 34 |
| Explosion | 50 | 41.2% | 32.0% | 22 |
| Arson | 50 | 27.9% | 25.0% | 24 |

54 videos had no person in any frame. The timing test's single Arrest video (23%) was not typical: across all 50 Arrest videos the rate is 75%. Burglary and Stealing really are lower (44–49%). Likely causes are long stretches with nobody in view, night footage, or small figures. I haven't checked the frames. For those frames the crop features equal the whole-frame features, so they add no information but lose none either.

### Person-crop heads on AR (4 official folds, 4-member ensembles)

The runs were set up before training. Each pairs with an existing baseline and keeps that baseline's settings:

| run | input | head | baseline |
|---|---|---|---|
| p1_textmil_person | person crops only | text-init MIL | t2_textmil_siglip |
| p2_textmil_siglip_person | whole frame + crops (class decided in whole-frame SigLIP space; the trunk sees both) | text-init MIL | t2_textmil_siglip |
| p3_mil_siglip_person | whole frame + crops | MIL | b4_mil_siglip |
| p4_mil_so400m_person | so400m whole frame + SigLIP2-B crops | MIL | q2_mil_so400m |

A text head can now sit on the crop slice (`text_backbone: siglip_person`). It reuses the SigLIP2-B text embeddings, because the same model encoded the crops (`head/model.py`). The runs went one at a time as a hidden scheduled task, 14:38–16:06 (19–26 min each).

| run | val macro-F1 (selection) | test acc | test macro-F1 | top-3 | group acc | binary AUC |
|---|---|---|---|---|---|---|
| t2_textmil_siglip | **0.505 ± 0.018** | 0.481 ± 0.024 | 0.478 ± 0.025 | 0.738 ± 0.012 | 0.564 ± 0.031 | 0.972 ± 0.019 |
| p1_textmil_person | 0.503 ± 0.012 | 0.476 ± 0.037 | 0.473 ± 0.038 | 0.743 ± 0.020 | 0.580 ± 0.016 | 0.974 ± 0.017 |
| p2_textmil_siglip_person | 0.496 ± 0.027 | 0.491 ± 0.069 | 0.482 ± 0.067 | 0.747 ± 0.039 | 0.583 ± 0.037 | 0.971 ± 0.022 |
| b4_mil_siglip | 0.491 ± 0.018 | 0.481 ± 0.027 | 0.472 ± 0.033 | 0.743 ± 0.016 | 0.560 ± 0.030 | 0.974 ± 0.011 |
| p3_mil_siglip_person | 0.499 ± 0.020 | 0.487 ± 0.045 | 0.477 ± 0.042 | 0.738 ± 0.013 | 0.582 ± 0.023 | 0.972 ± 0.018 |
| q2_mil_so400m | 0.556 ± 0.011 | 0.506 ± 0.028 | 0.498 ± 0.022 | 0.799 ± 0.016 | 0.601 ± 0.030 | 0.979 ± 0.023 |
| p4_mil_so400m_person | **0.567 ± 0.009** | 0.522 ± 0.039 | 0.514 ± 0.036 | 0.778 ± 0.018 | 0.621 ± 0.027 | 0.969 ± 0.033 |

At 8 segments the numbers are q2: val 0.556, test macro-F1 0.504, top-3 0.801. For p4: val 0.567, test macro-F1 0.512, top-3 0.786, group accuracy 0.622.

Weak classes, test F1 (mean ± std over folds) and Violence group recall (pooled, 144 videos):

| | t2 | p1 | p2 | b4 | p3 | q2 | p4 |
|---|---|---|---|---|---|---|---|
| Fighting | 0.352 ± 0.120 | 0.278 ± 0.058 | 0.337 ± 0.093 | 0.364 ± 0.132 | 0.324 ± 0.166 | 0.259 ± 0.041 | 0.236 ± 0.078 |
| Assault | 0.257 ± 0.096 | 0.272 ± 0.080 | 0.287 ± 0.122 | 0.208 ± 0.102 | 0.246 ± 0.128 | 0.254 ± 0.125 | 0.239 ± 0.090 |
| Abuse | 0.540 ± 0.144 | 0.550 ± 0.234 | 0.558 ± 0.217 | 0.581 ± 0.059 | 0.560 ± 0.185 | 0.580 ± 0.111 | 0.594 ± 0.130 |
| Shooting | 0.256 ± 0.073 | 0.221 ± 0.011 | 0.220 ± 0.113 | 0.231 ± 0.147 | 0.254 ± 0.140 | 0.241 ± 0.046 | 0.320 ± 0.160 |
| Violence group recall | 0.51 | 0.65 | 0.54 | 0.51 | 0.54 | 0.59 | 0.57 |

**Findings**
- **Fast mode: no change.** On validation, none of p1–p3 beats t2 (0.505). On test the SigLIP2-B variants all lie within ±0.01 macro-F1, well inside the fold spread. The crops would also add a detector to every uploaded video. t2 stays the fast mode.
- **Accurate mode: p4 is selected on validation** (0.567 vs q2's 0.556, about one fold standard deviation). On test it scores +0.016 macro-F1 and +0.02 group accuracy, but −0.02 top-3 and −0.01 binary AUC. Test fold spread is ±0.03–0.04, so the gain is small and not clearly beyond noise.
- **Person crops don't fix Fighting or Assault.** For p4 vs q2, Fighting goes 0.259 → 0.236 and Assault 0.254 → 0.239, both within noise. Abuse moves slightly up (0.580 → 0.594). Shooting rises 0.241 → 0.320, but its fold std is 0.16. These classes are nearly as person-rich as the others (83–84% of frames), so the bottleneck is telling the actions apart, not finding the people. Crops alone (p1) give the highest Violence *group* recall (0.65), but the gain is lost inside the group (Fighting 0.278).
- p4 has not been run on the final protocol, so there is no Anomaly_Test number yet. Its inference cost on the MX450 has not been measured: it adds RT-DETR plus SigLIP2-B crops on top of so400m, which is already ~3.5 min/video at 16 segments.

```
python training/v3/extract/verify_person.py --src training/v3/features/_staging_person
python -m training.v3.head.train_head --config training/v3/head/configs/study/p1_textmil_person.yaml   # likewise p2, p3, p4
python -m training.v3.head.report t2_textmil_siglip p1_textmil_person p2_textmil_siglip_person b4_mil_siglip p3_mil_siglip_person q2_mil_so400m p4_mil_so400m_person --subdir "fold*"
python -m training.v3.head.report q2_mil_so400m p4_mil_so400m_person --subdir "fold*" --segments 8
```

### Limit of the weak classes (2026-12-06)

Step 4 (RWF-2000 / CCTV-Fights) is **not pursued**; see `v3_step4_datasets.md`. Both datasets need an access request. The weak classes are therefore limited by UCF-Crime itself:
- Fighting, Assault, Abuse and Shooting each have **50 videos** in total.
- An AR training fold has about 3/4 of them, minus the validation hold-out.
- By comparison, Robbery and RoadAccidents have 150, and Burglary and Stealing 100.

Neither person crops (b) nor a group → class head (d) moved Fighting or Assault beyond fold-to-fold noise. The app handles them through the three-tier output instead: when the model isn't sure it answers "uncertain" + top-3, or the Violence group, rather than a confident wrong class (Phase 5 e).
