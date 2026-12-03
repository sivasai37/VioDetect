# VioDetect-CNN – Motion-Adaptive Frame Sampling Experiment Plan
**Experiment ID:** `EXP-CNN-MOTION-SAMPLING-V1`  
**Date:** November 2026  
**Status:** PROPOSED / READY FOR REVIEW (DO NOT TRAIN OR MODIFY EXISTING PIPELINES)  
**Authors:** Advanced Agentic Coding & Computer Vision Core Team  

---

## Executive Summary

Following the completion of the V2 Benchmark Evaluation and Misclassification Analysis, the V2 candidate model achieved **65.12% video-level test accuracy** (+4.65% over production 60.47%), with zero regressions. However, rigorous root-cause error analysis revealed a critical structural bottleneck common to both the production and V2 pipelines: **uniform 10-frame video sampling**.

In surveillance video analysis, violent and hazardous anomalies exhibit drastically different temporal durations:
- **Long-duration / Sustained Events:** `Arson` (lingering flames/smoke), `Vandalism` (extended property damage), `Fighting` (multi-second scuffles).
- **Short-duration / High-Impulse Events:** `Explosion` (detonation shockwave lasting 0.3–1.2 seconds, or 10–35 frames), `RoadAccidents` (impact and vehicle deformation lasting 0.5–2.0 seconds, or 15–60 frames).

When uniform sampling is applied to a 60-second video (1,800 frames at 30 fps), frames are sampled every 180 frames (every 6.0 seconds). A 1-second explosion or vehicle collision falling between sample intervals is **completely missed** ($0$ anomaly frames extracted) or, at best, captured in a single fleeting frame ($1$ anomaly frame out of 10). In the latter case, the video prediction vector is overwhelmed by 9 peaceful/empty background frames, causing the video-level prediction to fall below the anomaly threshold and default to `NormalVideos`.

This document details a controlled, hypothesis-driven experiment to design, implement, and validate a **Motion-Adaptive Frame Sampling Pipeline** (`motion_sampling_v1`).

---

## Step 1: Inspection of Existing Frame Extraction Implementation

A comprehensive read-only code audit was conducted across the production codebase and training experiments.

### 1.1 Production Inference Pipeline (`backend/services/video_service.py`)
In production inference, `VideoService.extract_frames(video_path, num_frames_to_extract=30)` executes:
```python
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
interval = max(1, total_frames // num_frames_to_extract)
for i in range(num_frames_to_extract):
    frame_idx = i * interval
    # read, resize to 224x224, normalize
```
- **Characteristics:** Fixed temporal step `interval = T // 30`.
- **Limitation:** In a 90-second video ($2,700$ frames), `interval = 90`. Any event occurring between frame $k$ and $k+90$ is invisible to the model.

### 1.2 Dataset V2 Preparation Pipeline (`prepare_combined_dataset_v2.py`)
In training dataset generation, `extract_uniform_frames(video_path, dest_dir, num_frames=10)` executes:
```python
interval = max(1, total_frames // num_frames)
for i in range(num_frames):
    frame_idx = min(i * interval, total_frames - 1)
    # read, resize to (224, 224), save as JPEG (quality=95)
```
- **Characteristics:** Exactly 10 frames per video are uniformly spaced across the entire video timeline.
- **Consequence for Training:** The CNN is trained predominantly on static background frames rather than the actual anomalous action peak, handicapping the model's feature extraction capability for transient crimes.

### 1.3 Baseline Manifest and Split Structure
The dataset splits are strictly governed by the authoritative manifest `backend/training/experiments/temporal_gru_v1/manifest.json` and verified in `dataset_v2_manifest.json`:
- **Training Set:** 569 videos (195 baseline videos + 374 newly added UCF-Crime `Anomaly_Train` videos).
- **Validation Set:** 42 baseline videos (420 frames).
- **Test Set:** 43 baseline videos (430 frames) — **STRICTLY HELD OUT AND FORBIDDEN FROM THIS EXPERIMENT**.

### 1.4 Production Class Index Order
All data loaders, models, and evaluation scripts must strictly preserve the verified 14-class alphabetical order:
1. `Abuse` (0)
2. `Arrest` (1)
3. `Arson` (2)
4. `Assault` (3)
5. `Burglary` (4)
6. `Explosion` (5)
7. `Fighting` (6)
8. `NormalVideos` (7)
9. `RoadAccidents` (8)
10. `Robbery` (9)
11. `Shooting` (10)
12. `Shoplifting` (11)
13. `Stealing` (12)
14. `Vandalism` (13)

---

## Step 2: Mathematical Formulation and Design of Motion Score

### 2.1 Inter-Frame Difference Energy
Let a video of total frames $T$ be represented as a sequence of frames $V = \{I_0, I_1, \dots, I_{T-1}\}$.

To ensure computational efficiency, frames are downsampled to a lightweight thumbnail resolution $H' \times W'$ ($64 \times 64$ pixels) and converted to single-channel grayscale $Y_t(x, y) \in [0, 255]$:
$$Y_t(x, y) = 0.299 R_t(x, y) + 0.587 G_t(x, y) + 0.114 B_t(x, y)$$

The absolute pixel-wise difference between consecutive frames is:
$$\Delta_t(x, y) = |Y_t(x, y) - Y_{t-1}(x, y)|, \quad \forall t \in [1, T-1]$$

The raw motion energy score $D_t$ at time $t$ is the spatial mean of frame differences:
$$D_t = \frac{1}{H' W'} \sum_{x=1}^{H'} \sum_{y=1}^{W'} \Delta_t(x, y)$$

### 2.2 Noise Filtering and Temporal Smoothing
Raw frame difference signals contain high-frequency sensor noise, video compression block artifacts, and minor jitter. To identify true motion envelopes, $D_t$ is smoothed using a 1D Gaussian kernel $G_\sigma$ (with $\sigma = 3$ frames, window size $W = 7$):
$$\tilde{D}_t = (D * G_\sigma)_t = \sum_{k=-3}^{3} D_{t-k} \cdot \frac{1}{\sqrt{2\pi}\sigma} \exp\left(-\frac{k^2}{2\sigma^2}\right)$$

### 2.3 Handling Camera Movement and Global Lighting Changes
Uncontrolled surveillance footage presents two major motion artifacts that can create false motion spikes:
1. **Global Illumination Changes:** Automatic camera exposure gain, light switching, or sunlight glare shifts the brightness of every pixel simultaneously.
2. **Global Camera Motion:** Pan, tilt, or zoom causes widespread optical flow across the entire visual field.

**Mitigation Algorithm (Spatial Contrast Filtering):**
A localized violent action (e.g., a person throwing a punch, an explosion plume, a vehicle crash) exhibits high variance in $\Delta_t(x, y)$—some regions change violently while background regions stay static. In contrast, global lighting or camera pans exhibit uniform, low-variance shifts across all pixels.

We define the spatial variance of frame differences:
$$\sigma_{\Delta, t}^2 = \frac{1}{H' W'} \sum_{x=1}^{H'} \sum_{y=1}^{W'} \left(\Delta_t(x, y) - D_t\right)^2$$
We compute the **Robust Localized Motion Energy** $S_t$:
$$S_t = \tilde{D}_t \cdot \left(\frac{\sigma_{\Delta, t}}{\tilde{D}_t + \epsilon}\right) = \sigma_{\Delta, t}$$
By weighting the motion score by the spatial standard deviation, uniform sensor shifts (where $\sigma_\Delta \approx 0$) are heavily attenuated, while localized high-intensity motion anomalies are amplified.

### 2.4 Redundancy Suppression (Temporal Non-Maximum Suppression)
Selecting the top $K$ largest motion scores greedily would result in selecting consecutive frames from the same single explosion ($t, t+1, t+2, t+3$). This redundancy wastes frame capacity.

**Temporal NMS Algorithm:**
1. Given motion scores $S = [S_1, S_2, \dots, S_{T-1}]$ and a refractory distance $\tau_{\min}$ (e.g., $\tau_{\min} = 15$ frames, corresponding to $\approx 0.5$ seconds at 30 fps).
2. Find the index of the highest peak:
   $$t^* = \arg\max_{t} S_t$$
3. If $S_{t^*} < \theta_{\text{noise}}$ (where $\theta_{\text{noise}} = \mu_S + 0.5 \sigma_S$), terminate peak selection.
4. Add $t^*$ to the selected set $P_{\text{motion}}$.
5. Suppress all temporal neighbors within the window:
   $$S_t \leftarrow 0, \quad \forall t \in [t^* - \tau_{\min}, t^* + \tau_{\min}]$$
6. Repeat until $K_{\text{motion}}$ peaks are selected or all scores are suppressed.

### 2.5 Hybrid Sampling Budget: Motion Peaks + Context Anchors
Pure motion sampling introduces a severe failure mode: if a model only sees high-motion peaks, it loses all scene context (e.g., store shelving before a shoplifting event, quiet room before domestic abuse, peaceful street before a robbery). Furthermore, for `NormalVideos` where no anomaly exists, pure motion sampling would pick up arbitrary mundane movements (e.g., a bird flying or tree leaves rustling), inflating false positives.

**The Hybrid Allocation Formula (10 frames total):**
- **$K_{\text{motion}} = 7$ frames:** Sampled from the top-ranked localized motion peaks via Temporal NMS.
- **$K_{\text{uniform}} = 3$ frames:** Static context anchors placed at $10\%$, $50\%$, and $90\%$ of total video duration ($t_{0.10}, t_{0.50}, t_{0.90}$).
- **Fallback Rule:** If a video contains fewer than 7 valid motion peaks above $\theta_{\text{noise}}$ (typical for static `NormalVideos` or subtle `Shoplifting`), the remaining slots are dynamically allocated via uniform spacing.
- **Chronological Reordering:** The union of 10 selected indices is sorted in ascending temporal order:
  $$\mathcal{T}_{\text{final}} = \text{sort}(P_{\text{motion}} \cup P_{\text{uniform}}), \quad |\mathcal{T}_{\text{final}}| = 10$$
  This ensures that when extracted frames are saved or fed to downstream models, temporal coherence is preserved.

---

## Step 3: Proposed Dataset Variant Design (`dataset_motion`)

### 3.1 Strict Split Preservation
The proposed dataset variant will be generated **strictly** from the training and validation splits of Dataset V2.
- **Training Videos:** Exactly 569 videos (195 baseline + 374 expanded).
- **Validation Videos:** Exactly 42 baseline videos.
- **Test Videos:** **0 videos (Held-out test set is 100% excluded)**.

### 3.2 Output Directory and Structure
```
backend/training/experiments/full14_expanded/motion_sampling_v1/
├── dataset_motion/
│   ├── train/
│   │   ├── Abuse/
│   │   ├── Arrest/
│   │   ├── Arson/
│   │   ├── Assault/
│   │   ├── Burglary/
│   │   ├── Explosion/
│   │   ├── Fighting/
│   │   ├── NormalVideos/
│   │   ├── RoadAccidents/
│   │   ├── Robbery/
│   │   ├── Shooting/
│   │   ├── Shoplifting/
│   │   ├── Stealing/
│   │   └── Vandalism/
│   └── val/
│       ├── Abuse/
│       └── ... (14 classes)
├── motion_dataset_manifest.json
├── motion_sampling_experiment_plan.md
└── motion_extraction_log.json
```

### 3.3 Frame Specifications
- **Number of frames per video:** Exactly 10 frames.
- **Resolution:** $224 \times 224 \times 3$ (RGB).
- **Interpolation:** `cv2.INTER_AREA` (optimal downsampling fidelity).
- **Compression:** JPEG, Quality = 95.
- **Naming Convention:** `<video_stem>_m000.jpg` through `<video_stem>_m009.jpg` (distinguishable from uniform frames `_f000.jpg`).

### 3.4 Expected Dataset Statistics

| Partition | Video Count | Frames / Video | Total Frames | Resolution | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train** | 569 | 10 | 5,690 | $224 \times 224 \times 3$ | Active in Experiment |
| **Validation** | 42 | 10 | 420 | $224 \times 224 \times 3$ | Active in Experiment (Model Selection) |
| **Test** | **43** | — | **0** | — | **HELD OUT / UNTOUCHED** |
| **Total Experiment** | **611** | **10** | **6,110** | **224 × 224 × 3** | **Zero Test Leakage** |

### Expected Distribution by Class (Train & Val):
- `Abuse`: 32 Train videos (320 frames), 3 Val videos (30 frames)
- `Arrest`: 34 Train videos (340 frames), 3 Val videos (30 frames)
- `Arson`: 36 Train videos (360 frames), 3 Val videos (30 frames)
- `Assault`: 34 Train videos (340 frames), 3 Val videos (30 frames)
- `Burglary`: 48 Train videos (480 frames), 3 Val videos (30 frames)
- `Explosion`: 30 Train videos (300 frames), 3 Val videos (30 frames)
- `Fighting`: 34 Train videos (340 frames), 3 Val videos (30 frames)
- `NormalVideos`: 105 Train videos (1,050 frames), 3 Val videos (30 frames)
- `RoadAccidents`: 57 Train videos (570 frames), 3 Val videos (30 frames)
- `Robbery`: 48 Train videos (480 frames), 3 Val videos (30 frames)
- `Shooting`: 23 Train videos (230 frames), 3 Val videos (30 frames)
- `Shoplifting`: 36 Train videos (360 frames), 3 Val videos (30 frames)
- `Stealing`: 37 Train videos (370 frames), 3 Val videos (30 frames)
- `Vandalism`: 15 Train videos (150 frames), 3 Val videos (30 frames)
- **Total:** 569 Train videos (5,690 frames), 42 Val videos (420 frames).

---

## Step 4: Controlled Experimental Protocol and Plan

To scientifically validate whether motion-adaptive sampling improves anomaly recognition, **all other experimental variables must be held strictly constant**.

### 4.1 Controlled Comparison Setup

| Parameter | Baseline Model (V2 Uniform) | Candidate Model (Motion-Adaptive V1) | Control Status |
| :--- | :--- | :--- | :--- |
| **Backbone Architecture** | ResNet50 (ImageNet weights, Frozen) | ResNet50 (ImageNet weights, Frozen) | **IDENTICAL** |
| **Classification Head** | GAP $\to$ Dense(256, ReLU) $\to$ Drop(0.5) $\to$ Dense(14, Softmax) | GAP $\to$ Dense(256, ReLU) $\to$ Drop(0.5) $\to$ Dense(14, Softmax) | **IDENTICAL** |
| **Input Shape** | $(224, 224, 3)$ | $(224, 224, 3)$ | **IDENTICAL** |
| **Preprocessing** | `tf.keras.applications.resnet50.preprocess_input` | `tf.keras.applications.resnet50.preprocess_input` | **IDENTICAL** |
| **Batch Size** | 16 | 16 | **IDENTICAL** |
| **Optimizer** | Adam ($\text{initial\_lr} = 5 \times 10^{-5}$) | Adam ($\text{initial\_lr} = 5 \times 10^{-5}$) | **IDENTICAL** |
| **Loss Function** | Categorical Crossentropy | Categorical Crossentropy | **IDENTICAL** |
| **Class Weighting** | Balanced inverse class frequencies | Balanced inverse class frequencies | **IDENTICAL** |
| **Epochs & Callbacks** | Max 20, EarlyStopping(patience=5, val_loss), ReduceLROnPlateau | Max 20, EarlyStopping(patience=5, val_loss), ReduceLROnPlateau | **IDENTICAL** |
| **Frame Sampling** | **Uniform 10-frame extraction** | **Hybrid Motion-Adaptive 10-frame extraction** | **INDEPENDENT VARIABLE** |

### 4.2 Evaluation Strategy on Validation Set
Evaluation will be performed strictly on the **42 validation videos** ($420$ extracted frames):
1. **Frame-Level Evaluation:**
   - Frame classification accuracy, cross-entropy loss, and macro-average F1-score across all 420 validation frames.
2. **Video-Level Evaluation (Production Inference Equivalent):**
   - Apply Top-3 frame aggregation with the validated NormalVideos confidence threshold ($0.35$):
     - Identify top-3 frame predictions with highest probability for any violent class.
     - Average the top-3 probabilities.
     - If the highest average class probability $< 0.35$, assign `NormalVideos`; otherwise, assign the class with maximum average probability.
3. **Primary Diagnostic Metrics:**
   - **Explosion & RoadAccidents Recall:** Measure whether the sensitivity on fast-transient anomalies improves without hurting precision.
   - **NormalVideos False Positive Rate:** Ensure motion sampling does not hallucinate violence on non-violent movement.
   - **Overall Video-Level Accuracy:** Compare directly against the 66.90% validation accuracy achieved by V2 Stage 1.

### 4.3 Expected Benefits
1. **Direct Event Capture:** An explosion or sudden vehicle collision that was previously skipped over will be detected by the motion energy score and extracted into the frame pool.
2. **Reduced Dilution:** Rather than 1 crime frame surrounded by 9 empty background frames, the model will see 4 to 7 frames of the actual crime in progress, preventing the NormalVideos override from suppressing true positives.
3. **Generalization to Variable Durations:** Both slow-burning crimes (via uniform anchors) and abrupt crimes (via motion peaks) are adequately represented.

### 4.4 Potential Failure Modes and Explicit Mitigations
1. **Camera Wobble / Wind-Induced Tree Motion:**
   - *Risk:* High motion energy in benign outdoor scenes.
   - *Mitigation:* Spatial variance weighting penalizes uniform shifts, and hybrid uniform anchors ($K_{\text{uniform}}=3$) ensure scene context is always present.
2. **Sudden Flash / Night Vision Irises:**
   - *Risk:* Rapid sensor rebalancing causes a 1-frame spike.
   - *Mitigation:* 1D Gaussian smoothing ($W=7, \sigma=3$) suppresses single-frame spikes; Temporal NMS ensures only sustained energy changes are prioritized.
3. **Static Crimes (Subtle Shoplifting / Pickpocketing):**
   - *Risk:* Motion energy is negligible.
   - *Mitigation:* Automatic threshold check ($\theta_{\text{noise}}$); if no peaks exceed noise floor, fallback gracefully to uniform sampling.

---

## Step 5: Implementation Roadmap & Python Pseudocode

### 5.1 Motion Extraction Algorithm Pseudocode

```python
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

def compute_video_motion_scores(
    video_path: Path,
    thumb_size: Tuple[int, int] = (64, 64)
) -> Tuple[np.ndarray, np.ndarray, int]:
    """
    Pass 1: Computes lightweight spatial-variance motion energy across all frames.
    Runs at >200 fps using downsampled 64x64 grayscale frames.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video_path}")
        
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 1:
        cap.release()
        return np.zeros(1), np.zeros(1), total_frames

    raw_scores = []
    spatial_vars = []
    
    ret, prev_frame = cap.read()
    if not ret:
        cap.release()
        return np.zeros(1), np.zeros(1), total_frames
        
    prev_gray = cv2.cvtColor(cv2.resize(prev_frame, thumb_size), cv2.COLOR_BGR2GRAY)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        curr_gray = cv2.cvtColor(cv2.resize(frame, thumb_size), cv2.COLOR_BGR2GRAY)
        
        diff = cv2.absdiff(curr_gray, prev_gray)
        mean_diff = float(np.mean(diff))
        std_diff = float(np.std(diff))
        
        raw_scores.append(mean_diff)
        spatial_vars.append(std_diff)
        prev_gray = curr_gray

    cap.release()
    return np.array(raw_scores), np.array(spatial_vars), total_frames


def select_hybrid_frame_indices(
    motion_scores: np.ndarray,
    spatial_vars: np.ndarray,
    total_frames: int,
    k_motion: int = 7,
    k_uniform: int = 3,
    refractory_window: int = 15
) -> List[int]:
    """
    Selects 10 representative frames:
    - k_motion frames selected via Temporal NMS on smoothed spatial variance energy.
    - k_uniform frames selected at 10%, 50%, 90% video progress.
    """
    if total_frames <= 10:
        return list(range(total_frames))
        
    # Temporal smoothing via 1D Gaussian kernel
    kernel = cv2.getGaussianKernel(ksize=7, sigma=2.0).flatten()
    smoothed_energy = np.convolve(spatial_vars, kernel, mode='same')
    
    # Noise threshold
    mu = float(np.mean(smoothed_energy))
    sigma = float(np.std(smoothed_energy))
    threshold = mu + 0.5 * sigma
    
    motion_peaks = []
    energy_copy = smoothed_energy.copy()
    
    for _ in range(k_motion):
        peak_idx = int(np.argmax(energy_copy))
        if energy_copy[peak_idx] < threshold:
            break  # No more salient motion peaks
            
        motion_peaks.append(peak_idx + 1)  # offset because diff is from frame 1
        
        # Suppress neighborhood (Temporal NMS)
        low = max(0, peak_idx - refractory_window)
        high = min(len(energy_copy), peak_idx + refractory_window + 1)
        energy_copy[low:high] = 0.0

    # Uniform context anchors
    uniform_anchors = [
        int(total_frames * 0.10),
        int(total_frames * 0.50),
        int(total_frames * 0.90)
    ]
    
    selected_indices = set(motion_peaks).union(set(uniform_anchors))
    
    # If fewer than 10 frames due to lack of motion peaks, fill with uniform spacing
    if len(selected_indices) < 10:
        step = max(1, total_frames // 10)
        for i in range(10):
            selected_indices.add(min(i * step, total_frames - 1))
            if len(selected_indices) == 10:
                break
                
    # Sort chronologically and clamp to bounds
    final_indices = sorted(list(selected_indices))[:10]
    return [max(0, min(idx, total_frames - 1)) for idx in final_indices]
```

### 5.2 Step-by-Step Execution Plan

```
[Phase 1: Pilot Algorithm Validation]
    ├── Select 5 pilot raw videos: 1 Explosion, 1 RoadAccidents, 1 Shoplifting, 1 Fighting, 1 NormalVideo
    ├── Run motion energy profiling and inspect selected frame timestamps vs actual event boundaries
    └── Confirm that explosion shockwaves and vehicle impacts are successfully captured

[Phase 2: Motion Dataset Generation (Dataset_Motion)]
    ├── Create standalone script `backend/training/experiments/full14_expanded/motion_sampling_v1/prepare_motion_dataset.py`
    ├── Extract exactly 5,690 Train frames (569 videos) and 420 Val frames (42 videos)
    ├── Strictly exclude all 43 held-out test videos
    ├── Generate `motion_dataset_manifest.json` and verification report
    └── Audit split integrity and verify 0% data leakage

[Phase 3: Model Training V2-Motion (Stage 1 Head-Only)]
    ├── Create `train_motion_stage1.py` with identical ResNet50 frozen architecture
    ├── Train on `dataset_motion/train` and validate on `dataset_motion/val`
    ├── Save checkpoint to `backend/training/experiments/full14_expanded/models/best_cnn_model_motion.h5`
    └── Log loss curves, epoch history, and early-stopping diagnostics

[Phase 4: Comparative Validation Benchmark]
    ├── Evaluate V2 Uniform Model vs Motion-Adaptive Model on identical validation videos
    ├── Calculate per-class precision, recall, and Top-3 video-level accuracy
    └── Generate formal comparative report `motion_sampling_vs_uniform_report.md`
```

---

## Step 6: Governance & Restriction Checklist

- [x] **No model trained or fine-tuned:** Only architecture and experimental design specified.
- [x] **No production code modified:** Production files (`backend/services/video_service.py`, `backend/model/best_cnn_model.h5`) untouched.
- [x] **No existing dataset modified:** `dataset_v2` and baseline raw videos preserved in place.
- [x] **Zero Test Set Leakage:** 43 held-out test videos are strictly excluded from dataset generation, profiling, and validation planning.
- [x] **Fully Reproducible:** Mathematical formulation, temporal NMS, and pseudocode are complete and deterministic.

