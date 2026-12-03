# VioDetect-CNN 14-Class Training & Model Accuracy Pipeline

This directory contains the training, fine-tuning, dataset ingestion, and evaluation infrastructure for improving the 14-class convolutional neural network model used in VioDetect-CNN.

---

## 1. Directory Structure

```text
backend/training/
├── dataset/
│   ├── train/            # Training split (70%) with subfolders for all 14 classes
│   ├── validation/       # Validation split (15%) with subfolders for all 14 classes
│   └── test/             # Test split (15%) with subfolders for all 14 classes
│       ├── Abuse/
│       ├── Arrest/
│       ├── Arson/
│       ├── Assault/
│       ├── Burglary/
│       ├── Explosion/
│       ├── Fighting/
│       ├── NormalVideos/
│       ├── RoadAccidents/
│       ├── Robbery/
│       ├── Shooting/
│       ├── Shoplifting/
│       ├── Stealing/
│       └── Vandalism/
├── scripts/
│   ├── inspect_dataset.py     # Verifies data integrity, sample counts, class balance, and missing classes
│   ├── prepare_dataset.py     # Extracts uniform frames from videos with strict video-level leakage prevention
│   ├── train_finetune.py      # Two-stage fine-tuning with early stopping, class weighting, and model checkpointing
│   ├── evaluate_model.py      # Evaluates models on the 14-class test set or tests single real-world videos
│   └── error_analysis.py      # Confusion matrix analysis and misclassification ranking
└── results/                   # Evaluation JSON metrics, confusion matrices, and training logs
```

---

## 2. The 14 Classification Classes

In strict alignment with `backend/utils/constants.py`:
1. `Abuse`
2. `Arrest`
3. `Arson`
4. `Assault`
5. `Burglary`
6. `Explosion`
7. `Fighting`
8. `NormalVideos` (the only non-violent class)
9. `RoadAccidents`
10. `Robbery`
11. `Shooting`
12. `Shoplifting`
13. `Stealing`
14. `Vandalism`

---

## 3. Workflow & Usage

### Step 1: Ingest & Prepare Raw Videos
Place raw video clips in a folder structured by class name, then run:
```bash
python scripts/prepare_dataset.py --source /path/to/raw_videos --frames-per-video 10
```
*Features:*
- Extracts 10 uniformly spaced frames across each video's duration.
- Applies strict **video-level deterministic splitting** (70% train / 15% val / 15% test) so frames from the same video **never** cross into test or validation splits.

### Step 2: Verify Dataset Quality & Integrity
```bash
python scripts/inspect_dataset.py
```
Outputs a full 14-class sample count table, checks for corrupted files, calculates balanced class weights, and writes a report to `results/dataset_quality_report.json`.

### Step 3: Run Baseline Evaluation
Evaluate the production baseline model (`backend/model/best_cnn_model.h5`):
```bash
python scripts/evaluate_model.py --model-path ../model/best_cnn_model.h5 --model-name baseline_model
```
Or test a single video directly:
```bash
python scripts/evaluate_model.py --video "C:/Users/kiran/Downloads/Media2.mp4"
```

### Step 4: Fine-Tune the 14-Class Model
```bash
python scripts/train_finetune.py --batch-size 16 --stage1-epochs 10 --stage1-lr 1e-5
```
*Safety Guarantees:*
- Never overwrites `best_cnn_model.h5`.
- Saves candidate model to `backend/model/improved_cnn_model.h5`.
- Employs data augmentation only during training (horizontal flip, small rotation, zoom, brightness shifts).
- Uses class weighting to handle class imbalances.
- Uses `EarlyStopping` and `ReduceLROnPlateau`.

### Step 5: Evaluate & Compare Candidate Model
```bash
python scripts/evaluate_model.py --model-path ../model/improved_cnn_model.h5 --model-name candidate_model
python scripts/error_analysis.py --eval-file results/eval_candidate_model.json
```

---

## 4. Safety & Reproducibility Rules

1. **Deterministic Random Seeds**: A seed of `42` is fixed across data generation, numpy, and TensorFlow.
2. **Leakage Protection**: Splitting is executed strictly by source video identity.
3. **No Overwriting**: `best_cnn_model.h5` is preserved untouched. All candidates are written to `improved_cnn_model.h5`.
