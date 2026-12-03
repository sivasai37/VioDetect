# VioDetect-CNN: Model Training V2 (Stage 1) Execution Report

> **Execution Timestamp**: 2026-11-02 01:09:42  
> **Dataset**: `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\dataset_v2` (Corrected Dataset V2)  
> **Architecture**: ResNet50 (Frozen Backbone) + GAP + Dense(256) + Dropout(0.5) + Dense(14, Softmax)  
> **Status**: **TRAINING COMPLETE (BEST CANDIDATE MODEL PERSISTED)**  

---

## 1. Executive Performance Summary

| Metric Item | Observed Result | Description |
| :--- | :---: | :--- |
| **Best Epoch** | **Epoch 4** | Epoch with lowest validation loss |
| **Validation Loss at Best Epoch** | **1.1157** | Primary checkpoint selection metric |
| **Validation Accuracy at Best Epoch** | **66.90%** | 14-class frame-level validation accuracy |
| **Training Loss at Best Epoch** | **0.6642** | Training loss corresponding to best checkpoint |
| **Training Accuracy at Best Epoch** | **78.68%** | Frame-level training classification accuracy |
| **Total Epochs Run** | **9 / 20** | Number of epochs completed |
| **Early Stopping Triggered** | **True** | Early stopping halted training early |
| **Final Learning Rate** | **6.25e-06** | Dynamic rate after ReduceLROnPlateau |
| **Candidate Model File** | `best_cnn_model_v2.h5` | Saved to `backend/training/experiments/full14_expanded/models/` |
| **Candidate Model Size** | **101,242,088 bytes** | 96.55 MB |
| **Execution Duration** | **3333.24s** | 55.55 minutes |

---

## 2. Epoch-by-Epoch Metric Progression

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy | Best Checkpoint |
| :-: | :---: | :---: | :---: | :---: | :---: |
|  1 | 0.9439 | 70.16% | 1.1533 | 66.67% |  |
|  2 | 0.8003 | 74.04% | 1.1633 | 66.90% |  |
|  3 | 0.7220 | 76.94% | 1.1702 | 67.38% |  |
|  4 | 0.6642 | 78.68% | 1.1157 | 66.90% | 🌟 **BEST** |
|  5 | 0.6122 | 80.67% | 1.1160 | 67.38% |  |
|  6 | 0.5853 | 81.44% | 1.1552 | 67.62% |  |
|  7 | 0.5838 | 81.74% | 1.1557 | 66.90% |  |
|  8 | 0.5486 | 82.72% | 1.1765 | 65.71% |  |
|  9 | 0.5385 | 83.04% | 1.1576 | 66.19% |  |

---

## 3. Class Weights Applied During Training

| Class Index | Class Name | Weight Applied | Training Distribution |
| :-: | :--- | :---: | :--- |
| ` 0` | **Abuse** | `0.9677` | Balanced across 5,690 frames |
| ` 1` | **Arrest** | `0.9913` | Balanced across 5,690 frames |
| ` 2` | **Arson** | `0.9913` | Balanced across 5,690 frames |
| ` 3` | **Assault** | `0.9237` | Balanced across 5,690 frames |
| ` 4` | **Burglary** | `0.9237` | Balanced across 5,690 frames |
| ` 5` | **Explosion** | `1.2316` | Balanced across 5,690 frames |
| ` 6` | **Fighting** | `0.9913` | Balanced across 5,690 frames |
| ` 7` | **NormalVideos** | `0.9452` | Balanced across 5,690 frames |
| ` 8` | **RoadAccidents** | `0.9237` | Balanced across 5,690 frames |
| ` 9` | **Robbery** | `0.9237` | Balanced across 5,690 frames |
| `10` | **Shooting** | `1.2701` | Balanced across 5,690 frames |
| `11` | **Shoplifting** | `1.1954` | Balanced across 5,690 frames |
| `12` | **Stealing** | `0.9237` | Balanced across 5,690 frames |
| `13` | **Vandalism** | `0.9677` | Balanced across 5,690 frames |

---

## 4. Compliance & Safety Verification

1. **Production Safety**: The production model (`backend/model/best_cnn_model.h5`) was verified untouched.
2. **Dataset Isolation**: All 6,540 images and metadata in Dataset V2 remain unmodified.
3. **Test Partition Shielding**: The test split (`dataset_v2/test/`, 430 frames / 43 videos) was completely excluded from training.
4. **Held-Out Evaluation Ready**: The candidate model `best_cnn_model_v2.h5` is stored safely on Drive D, awaiting user authorization for final benchmark evaluation.
