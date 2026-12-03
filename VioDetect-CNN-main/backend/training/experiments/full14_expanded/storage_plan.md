# VioDetect-CNN Dataset Expansion: D: Drive Storage & Architecture Plan

> **Author**: Antigravity Assistant  
> **Date**: October 2026  
> **Target Experiment**: `full14_expanded`  
> **Current Free Disk Space**:  
> - **Drive D:**: **864.8 GB Free** (Safe primary storage)  
> - **Drive C:**: **25.29 GB Free** (Critically constrained OS partition)  

---

## 1. Executive Summary & Storage Feasibility

Your workspace and virtual environment are already located on Drive D (`D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\`). However, in standard machine learning pipelines on Windows, Python libraries (such as Hugging Face Hub, Keras, and Windows temporary folders) quietly default to caching files under `C:\Users\<user>\.cache` and `C:\Users\<user>\AppData\Local\Temp`.

Because Drive C has only **25.29 GB free**, downloading ~10.5 GB of raw video and generating frames on Drive C would consume nearly **50% of your remaining system drive**, risking operating system lockups, paging file starvation, and Windows update failures.

By contrast, Drive D has **864.8 GB free**. Storing the entire expanded pipeline on Drive D will consume **~11.5 GB total**, which represents only **1.33% of Drive D's capacity**, leaving over 853 GB free.

This plan details how to direct all downloads, frame extractions, feature arrays, and checkpoints exclusively to Drive D while keeping your existing Python environment, production model, and baseline datasets 100% untouched.

---

## 2. Storage Footprint Projection by Pipeline Stage

| Pipeline Stage | Artifact Description | File Count | Unit Size | Total Storage on D: |
| :--- | :--- | :---: | :---: | :---: |
| **1. Raw Video Download** | H.264 MP4 videos from UCF-Crime | 374 videos | ~28.8 MB / video | **10.52 GB** (10,768 MB) |
| **2. Frame Extraction (Uniform)** | 224×224 JPEG frames (10 frames/vid) | 3,740 frames | ~40 KB / frame | **0.15 GB** (~150 MB) |
| *Alternative: 30 frames/vid* | *Dense frame sampling (30 frames/vid)* | *11,220 frames* | *~40 KB / frame* | *0.45 GB (~450 MB)* |
| **3. Feature Caching (Optional)** | ResNet50 GAP vectors `(30, 2048)` `.npy` | 374 arrays | ~245 KB / array | **0.09 GB** (~92 MB) |
| **4. Checkpoints & Logs** | Best model checkpoints (`.h5`) + logs | 3 checkpoints | ~95 MB / checkpoint | **0.29 GB** (~290 MB) |
| **5. Manifests & Metadata** | JSON tracking files & dry-run reports | 5 files | < 1 MB | **< 0.01 GB** |
| **TOTAL ESTIMATED FOOTPRINT** | **Complete Expanded Pipeline** | **~4,500 files** | — | **~11.05 GB to 11.50 GB** |

> **Conclusion**: Drive D has more than **75 times** the space needed for the entire dataset expansion.

---

## 3. Audit of Existing Scripts & Hidden "C: Drive Traps"

To ensure zero spillover onto Drive C, we audited the existing training scripts and runtime defaults:

### Trap 1: Hugging Face Default Cache (`HF_HOME`)
- **Default Behavior**: Standard calls to `huggingface_hub.hf_hub_download` store cached blobs in `C:\Users\kiran\.cache\huggingface\hub\`.
- **Observation in `download_full14.py`**: The previous full14 script explicitly averted this by specifying:
  ```python
  HF_CACHE_DIR = Path("D:/huggingface_cache/ucf-crime")
  ```
- **Current Behavior in `download_full14_expanded.py`**: The new helper downloads directly via streaming HTTPS to destination folders on Drive D without using the Hugging Face local blob cache.
- **Recommendation**: Set `HF_HOME=D:\huggingface_cache` in your PowerShell environment to guarantee that any Hugging Face API call or model weight fetch remains on Drive D.

### Trap 2: Frame Extraction Destination (`prepare_dataset.py`)
- **Default Path**: `DEFAULT_DATASET_ROOT = Path(__file__).resolve().parent.parent / "dataset"` (`D:\kiran\...\backend\training\dataset`).
- **Configurability**: Already supports `--output` / `--destination`.
- **Recommendation**: Never use the default shared `backend/training/dataset` folder for new experiments. Explicitly pass:
  ```bash
  --output backend/training/experiments/full14_expanded/dataset
  ```
  This keeps the expanded dataset completely isolated from the baseline dataset.

### Trap 3: Model Output & Baseline Protection (`train_finetune.py`)
- **Default Path**: `DEFAULT_IMPROVED_MODEL_PATH = MODEL_DIR / "improved_cnn_model.h5"`.
- **Configurability**: Already supports `--model-out` and `--dataset`.
- **Safety Feature**: `train_finetune.py` has a built-in abort check preventing any overwrite of `best_cnn_model.h5`.
- **Recommendation**: Save candidate models directly inside the experiment's results folder:
  ```bash
  --model-out backend/training/experiments/full14_expanded/results/candidate_full14_expanded.h5
  ```

### Trap 4: Windows Temporary Folder (`%TEMP%`)
- **Default Path**: `C:\Users\kiran\AppData\Local\Temp`.
- **Risk**: Some Python extraction routines or unzipping libraries stage intermediate files in `%TEMP%`.
- **Recommendation**: For heavy processing sessions, point PowerShell's session `$env:TEMP` to `D:\temp_cache`.

---

## 4. Recommended Directory Structure on Drive D

To keep your workspace clean and organized, all artifacts for this expansion should live inside the self-contained experiment folder:

```
D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\experiments\full14_expanded\
├── download_full14_expanded.py       # Download helper script (dry-run & download modes)
├── manifest.json                     # Audit log tracking all 374 videos, URLs, hashes
├── storage_plan.md                   # This storage and architecture document
├── raw/                              # STAGED RAW VIDEOS (~10.5 GB on D:)
│   ├── Abuse/                        # 28 videos
│   ├── Arrest/                       # 27 videos
│   ├── Arson/                        # 27 videos
│   ├── Assault/                      # 30 videos
│   ├── Burglary/                     # 30 videos
│   ├── Explosion/                    # 19 videos
│   ├── Fighting/                     # 27 videos
│   ├── NormalVideos/                 # 30 videos
│   ├── RoadAccidents/                # 30 videos
│   ├── Robbery/                      # 30 videos
│   ├── Shooting/                     # 18 videos
│   ├── Shoplifting/                  # 20 videos
│   ├── Stealing/                     # 30 videos
│   └── Vandalism/                    # 28 videos
├── dataset/                          # EXTRACTED FRAMES (~0.15 GB on D:)
│   ├── train/                        # 70% of videos (class subfolders)
│   ├── validation/                   # 15% of videos (class subfolders)
│   └── test/                         # 15% of videos (class subfolders)
├── cached_features/                  # OPTIONAL FEATURE ARRAYS (~0.09 GB on D:)
│   └── (30, 2048) .npy arrays        # For temporal GRU or diagnostic experiments
└── results/                          # MODEL CHECKPOINTS & METRICS (~0.30 GB on D:)
    ├── candidate_model.h5            # New candidate weights (isolated from production)
    └── evaluation_report.json        # Accuracy, confusion matrix, and F1 logs
```

---

## 5. Identified Configurable Paths Matrix

| Component | Parameter / Path | Default Path | Recommended D: Path | How to Configure |
| :--- | :--- | :--- | :--- | :--- |
| **Download Helper** | Raw Videos Directory | `full14_expanded/raw` | `D:\kiran\...\full14_expanded\raw` | Built into script; supports `--dest-dir` |
| **Download Helper** | Manifest Path | `full14_expanded/manifest.json` | `D:\kiran\...\full14_expanded\manifest.json` | Script root on D: |
| **Hugging Face Hub** | Hub Cache Directory | `C:\Users\kiran\.cache\huggingface` | `D:\huggingface_cache` | Set `$env:HF_HOME = "D:\huggingface_cache"` |
| **Dataset Prep** | Source Raw Directory | None (Required) | `backend/training/experiments/full14_expanded/raw` | Pass `--source <path>` |
| **Dataset Prep** | Output Frames Root | `backend/training/dataset` | `backend/training/experiments/full14_expanded/dataset` | Pass `--output <path>` |
| **Model Training** | Training Dataset Root | `backend/training/dataset` | `backend/training/experiments/full14_expanded/dataset` | Pass `--dataset <path>` |
| **Model Training** | Output Model Path | `backend/model/improved_cnn_model.h5` | `full14_expanded/results/candidate_cnn.h5` | Pass `--model-out <path>` |
| **System Temp** | Temporary File Staging | `C:\Users\kiran\AppData\Local\Temp` | `D:\temp_cache` | Set `$env:TEMP = "D:\temp_cache"` |

---

## 6. Safe Step-by-Step Commands for Future Execution

When you choose to proceed with downloads, frame extraction, or training in the future, follow these safe commands:

### Step 1: Set PowerShell Environment Variables (Protects C:)
```powershell
# In your PowerShell session:
$env:HF_HOME = "D:\huggingface_cache"
$env:TEMP = "D:\temp_cache"
New-Item -ItemType Directory -Force -Path "D:\huggingface_cache", "D:\temp_cache" | Out-Null
```

### Step 2: Download Candidates (Targeted or Full)
```powershell
# Dry-run preview (0 downloads):
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" "backend\training\experiments\full14_expanded\download_full14_expanded.py"

# Download a single test class (e.g. Shooting, ~200 MB on D:):
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" "backend\training\experiments\full14_expanded\download_full14_expanded.py" --class-filter Shooting --download

# Download all 374 videos (~10.5 GB on D:):
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" "backend\training\experiments\full14_expanded\download_full14_expanded.py" --download
```

### Step 3: Extract Uniform Frames (Isolated on D:)
```powershell
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" "backend\training\scripts\prepare_dataset.py" `
  --source "backend\training\experiments\full14_expanded\raw" `
  --output "backend\training\experiments\full14_expanded\dataset" `
  --frames-per-video 10 `
  --seed 42
```

### Step 4: Fine-Tune Candidate Model (Protected Checkpoint on D:)
```powershell
& "d:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\venv\Scripts\python.exe" "backend\training\scripts\train_finetune.py" `
  --dataset "backend\training\experiments\full14_expanded\dataset" `
  --model-out "backend\training\experiments\full14_expanded\results\candidate_expanded_cnn.h5" `
  --epochs 15 `
  --batch-size 16
```

---

## 7. Safety Invariants Confirmed

- **Drive C Safety**: Zero raw videos, frame batches, or heavy model weights will touch Drive C.
- **Production Code Untouched**: Prediction services, video services, and web app endpoints are completely isolated from this workflow.
- **Production Weights Untouched**: [`backend/models/best_cnn_model.h5`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/models/best_cnn_model.h5) and its backup remain read-only.
- **Python Virtual Environment**: Existing packages in [`backend/venv`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/venv) remain unmodified on Drive D.
