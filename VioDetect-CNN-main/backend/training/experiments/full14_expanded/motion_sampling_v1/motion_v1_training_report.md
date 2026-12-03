# VioDetect-CNN: Motion-Adaptive Model Training V1 Execution Report

> **Execution Timestamp**: 2026-11-02 17:20:21  
> **Dataset**: `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\motion_sampling_v1\dataset_motion` (Motion-Adaptive Dataset V1)  
> **Architecture**: ResNet50 (Frozen Backbone) + GAP + Dense(256) + Dropout(0.5) + Dense(14, Softmax)  
> **Status**: **TRAINING COMPLETE (BEST CANDIDATE MODEL PERSISTED)**  

---

## 1. Executive Performance Summary

| Metric Item | Observed Result | Description |
| :--- | :---: | :--- |
| **Best Epoch** | **Epoch 4** | Epoch with lowest validation loss |
| **Validation Loss at Best Epoch** | **1.1862** | Primary checkpoint selection metric |
| **Validation Accuracy at Best Epoch** | **66.90%** | 14-class frame-level validation accuracy |
| **Training Loss at Best Epoch** | **0.7778** | Training loss corresponding to best checkpoint |
| **Training Accuracy at Best Epoch** | **75.15%** | Frame-level training classification accuracy |
| **Total Epochs Run** | **9 / 20** | Number of epochs completed |
| **Early Stopping Triggered** | **True** | Early stopping halted training early |
| **Final Learning Rate** | **6.25e-06** | Dynamic rate after ReduceLROnPlateau |
| **Candidate Model File** | `best_cnn_model_motion_v1.h5` | Saved to `backend/training/experiments/full14_expanded/motion_sampling_v1/models/` |
| **Candidate Model Size** | **101,242,088 bytes** | 96.55 MB |
| **Execution Duration** | **3296.33s** | 54.94 minutes |

---

## 2. Epoch-by-Epoch Metric Progression

| Epoch | Training Loss | Training Accuracy | Validation Loss | Validation Accuracy | Best Checkpoint |
| :-: | :---: | :---: | :---: | :---: | :---: |
|  1 | 1.0929 | 65.06% | 1.2140 | 63.33% |  |
|  2 | 0.9348 | 69.72% | 1.2333 | 65.00% |  |
|  3 | 0.8587 | 72.88% | 1.2235 | 65.48% |  |
|  4 | 0.7778 | 75.15% | 1.1862 | 66.90% | 🌟 **BEST** |
|  5 | 0.7269 | 76.96% | 1.2129 | 65.00% |  |
|  6 | 0.7197 | 76.89% | 1.2211 | 63.57% |  |
|  7 | 0.6986 | 77.68% | 1.2080 | 64.29% |  |
|  8 | 0.6610 | 78.59% | 1.2264 | 64.76% |  |
|  9 | 0.6591 | 79.49% | 1.2234 | 65.24% |  |

---

## 3. Class Weights Applied During Training

| Class Index | Class Name | Weight Applied | Training Distribution |
| :-: | :--- | :---: | :--- |
| ` 0` | **Abuse** | `0.9677` | Balanced across 5,690 motion-sampled frames |
| ` 1` | **Arrest** | `0.9913` | Balanced across 5,690 motion-sampled frames |
| ` 2` | **Arson** | `0.9913` | Balanced across 5,690 motion-sampled frames |
| ` 3` | **Assault** | `0.9237` | Balanced across 5,690 motion-sampled frames |
| ` 4` | **Burglary** | `0.9237` | Balanced across 5,690 motion-sampled frames |
| ` 5` | **Explosion** | `1.2316` | Balanced across 5,690 motion-sampled frames |
| ` 6` | **Fighting** | `0.9913` | Balanced across 5,690 motion-sampled frames |
| ` 7` | **NormalVideos** | `0.9452` | Balanced across 5,690 motion-sampled frames |
| ` 8` | **RoadAccidents** | `0.9237` | Balanced across 5,690 motion-sampled frames |
| ` 9` | **Robbery** | `0.9237` | Balanced across 5,690 motion-sampled frames |
| `10` | **Shooting** | `1.2701` | Balanced across 5,690 motion-sampled frames |
| `11` | **Shoplifting** | `1.1954` | Balanced across 5,690 motion-sampled frames |
| `12` | **Stealing** | `0.9237` | Balanced across 5,690 motion-sampled frames |
| `13` | **Vandalism** | `0.9677` | Balanced across 5,690 motion-sampled frames |

---

## 4. Compliance & Safety Verification

1. **Production Safety**: The production model (`backend/model/best_cnn_model.h5`) was verified untouched.
2. **V2 Model Safety**: The previous candidate model (`best_cnn_model_v2.h5`) was verified untouched.
3. **Dataset Isolation**: All 6,110 images in `dataset_motion` remain unmodified.
4. **Test Partition Shielding**: The test split (430 frames / 43 videos) was completely excluded from training.
5. **Controlled Comparison Ready**: Candidate model `best_cnn_model_motion_v1.h5` persisted separately for comparative validation.
