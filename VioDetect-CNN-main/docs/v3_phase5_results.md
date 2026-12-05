# VioDetect v3 — Phase 5 results: app output and weak classes

Status: 2026-12-06. Numbers come from run folders under `backend/training/v3/runs/` (`summary.json`, `predictions*.csv`, `calibration*.json`), produced with `head/report.py` and `head/calibrate.py`.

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
