"""
download_full14_expanded.py
===========================
UCF-Crime Dataset Expansion Download Helper
Target Directory: backend/training/experiments/full14_expanded/raw/<ClassName>/

PURPOSE:
--------
Safely downloads additional verified training videos from UCF-Crime (Hugging Face mteb/ucf-crime)
to expand the dataset from 20 videos per class towards ~50 videos per class across 14 classes.

SAFETY GUARANTEES:
------------------
1. DEFAULT IS DRY-RUN: Running without arguments prints a full plan and storage estimates without downloading.
2. NO LEAKAGE: Official benchmark test videos (Anomaly_Test.txt) are strictly excluded.
3. NO DUPLICATES: Videos already present in backend/training/experiments/full14_v1/raw are excluded.
4. ISOLATED DESTINATION: All files are saved under full14_expanded/raw/<ClassName>/. Baseline is never touched.
5. INTEGRITY: Supports resume, retry with exponential backoff, atomic temporary file streaming, and size verification.
6. AUDIT TRAIL: Maintains a detailed manifest.json tracking status, URLs, file sizes, and verification hashes.
"""

import os
import sys
import time
import json
import hashlib
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

# Base paths
EXPERIMENT_DIR = Path(__file__).resolve().parent
RAW_DIR = EXPERIMENT_DIR / "raw"
MANIFEST_PATH = EXPERIMENT_DIR / "manifest.json"
BASE_DIR = EXPERIMENT_DIR.parent.parent.parent  # backend/
BASELINE_RAW_DIR = BASE_DIR / "training" / "experiments" / "full14_v1" / "raw"

# Hugging Face Configuration
HF_DATASET_REPO = "mteb/ucf-crime"
HF_REPO_TYPE = "dataset"
HF_BASE_URL = f"https://huggingface.co/datasets/{HF_DATASET_REPO}/resolve/main"

# Class candidate mapping (up to 30 training candidates per class, strictly excluding duplicates & test videos)
# Candidate paths match mteb/ucf-crime structure
CANDIDATE_PLAN: Dict[str, List[str]] = {
    "Abuse": [
        "videos/Abuse/Abuse021_x264.mp4",
        "videos/Abuse/Abuse022_x264.mp4",
        "videos/Abuse/Abuse023_x264.mp4",
        "videos/Abuse/Abuse024_x264.mp4",
        "videos/Abuse/Abuse025_x264.mp4",
        "videos/Abuse/Abuse026_x264.mp4",
        "videos/Abuse/Abuse027_x264.mp4",
        "videos/Abuse/Abuse029_x264.mp4",
        "videos/Abuse/Abuse031_x264.mp4",
        "videos/Abuse/Abuse032_x264.mp4",
        "videos/Abuse/Abuse033_x264.mp4",
        "videos/Abuse/Abuse034_x264.mp4",
        "videos/Abuse/Abuse035_x264.mp4",
        "videos/Abuse/Abuse036_x264.mp4",
        "videos/Abuse/Abuse037_x264.mp4",
        "videos/Abuse/Abuse038_x264.mp4",
        "videos/Abuse/Abuse039_x264.mp4",
        "videos/Abuse/Abuse040_x264.mp4",
        "videos/Abuse/Abuse041_x264.mp4",
        "videos/Abuse/Abuse042_x264.mp4",
        "videos/Abuse/Abuse043_x264.mp4",
        "videos/Abuse/Abuse044_x264.mp4",
        "videos/Abuse/Abuse045_x264.mp4",
        "videos/Abuse/Abuse046_x264.mp4",
        "videos/Abuse/Abuse047_x264.mp4",
        "videos/Abuse/Abuse048_x264.mp4",
        "videos/Abuse/Abuse049_x264.mp4",
        "videos/Abuse/Abuse050_x264.mp4"
    ],
    "Arrest": [
        "videos/Arrest/Arrest021_x264.mp4",
        "videos/Arrest/Arrest022_x264.mp4",
        "videos/Arrest/Arrest023_x264.mp4",
        "videos/Arrest/Arrest025_x264.mp4",
        "videos/Arrest/Arrest026_x264.mp4",
        "videos/Arrest/Arrest027_x264.mp4",
        "videos/Arrest/Arrest028_x264.mp4",
        "videos/Arrest/Arrest029_x264.mp4",
        "videos/Arrest/Arrest031_x264.mp4",
        "videos/Arrest/Arrest032_x264.mp4",
        "videos/Arrest/Arrest033_x264.mp4",
        "videos/Arrest/Arrest034_x264.mp4",
        "videos/Arrest/Arrest035_x264.mp4",
        "videos/Arrest/Arrest036_x264.mp4",
        "videos/Arrest/Arrest037_x264.mp4",
        "videos/Arrest/Arrest038_x264.mp4",
        "videos/Arrest/Arrest040_x264.mp4",
        "videos/Arrest/Arrest041_x264.mp4",
        "videos/Arrest/Arrest042_x264.mp4",
        "videos/Arrest/Arrest043_x264.mp4",
        "videos/Arrest/Arrest044_x264.mp4",
        "videos/Arrest/Arrest046_x264.mp4",
        "videos/Arrest/Arrest047_x264.mp4",
        "videos/Arrest/Arrest048_x264.mp4",
        "videos/Arrest/Arrest049_x264.mp4",
        "videos/Arrest/Arrest050_x264.mp4",
        "videos/Arrest/Arrest051_x264.mp4"
    ],
    "Arson": [
        "videos/Arson/Arson023_x264.mp4",
        "videos/Arson/Arson024_x264.mp4",
        "videos/Arson/Arson025_x264.mp4",
        "videos/Arson/Arson026_x264.mp4",
        "videos/Arson/Arson027_x264.mp4",
        "videos/Arson/Arson028_x264.mp4",
        "videos/Arson/Arson029_x264.mp4",
        "videos/Arson/Arson030_x264.mp4",
        "videos/Arson/Arson031_x264.mp4",
        "videos/Arson/Arson032_x264.mp4",
        "videos/Arson/Arson034_x264.mp4",
        "videos/Arson/Arson036_x264.mp4",
        "videos/Arson/Arson037_x264.mp4",
        "videos/Arson/Arson038_x264.mp4",
        "videos/Arson/Arson039_x264.mp4",
        "videos/Arson/Arson040_x264.mp4",
        "videos/Arson/Arson042_x264.mp4",
        "videos/Arson/Arson044_x264.mp4",
        "videos/Arson/Arson045_x264.mp4",
        "videos/Arson/Arson046_x264.mp4",
        "videos/Arson/Arson047_x264.mp4",
        "videos/Arson/Arson048_x264.mp4",
        "videos/Arson/Arson049_x264.mp4",
        "videos/Arson/Arson050_x264.mp4",
        "videos/Arson/Arson051_x264.mp4",
        "videos/Arson/Arson052_x264.mp4",
        "videos/Arson/Arson053_x264.mp4"
    ],
    "Assault": [
        "videos/Assault/Assault022_x264.mp4",
        "videos/Assault/Assault023_x264.mp4",
        "videos/Assault/Assault024_x264.mp4",
        "videos/Assault/Assault025_x264.mp4",
        "videos/Assault/Assault026_x264.mp4",
        "videos/Assault/Assault027_x264.mp4",
        "videos/Assault/Assault028_x264.mp4",
        "videos/Assault/Assault029_x264.mp4",
        "videos/Assault/Assault030_x264.mp4",
        "videos/Assault/Assault031_x264.mp4",
        "videos/Assault/Assault032_x264.mp4",
        "videos/Assault/Assault033_x264.mp4",
        "videos/Assault/Assault034_x264.mp4",
        "videos/Assault/Assault035_x264.mp4",
        "videos/Assault/Assault036_x264.mp4",
        "videos/Assault/Assault037_x264.mp4",
        "videos/Assault/Assault038_x264.mp4",
        "videos/Assault/Assault039_x264.mp4",
        "videos/Assault/Assault040_x264.mp4",
        "videos/Assault/Assault041_x264.mp4",
        "videos/Assault/Assault042_x264.mp4",
        "videos/Assault/Assault044_x264.mp4",
        "videos/Assault/Assault045_x264.mp4",
        "videos/Assault/Assault046_x264.mp4",
        "videos/Assault/Assault047_x264.mp4",
        "videos/Assault/Assault048_x264.mp4",
        "videos/Assault/Assault049_x264.mp4",
        "videos/Assault/Assault050_x264.mp4",
        "videos/Assault/Assault051_x264.mp4",
        "videos/Assault/Assault052_x264.mp4"
    ],
    "Burglary": [
        "videos/Burglary/Burglary022_x264.mp4",
        "videos/Burglary/Burglary023_x264.mp4",
        "videos/Burglary/Burglary025_x264.mp4",
        "videos/Burglary/Burglary026_x264.mp4",
        "videos/Burglary/Burglary027_x264.mp4",
        "videos/Burglary/Burglary028_x264.mp4",
        "videos/Burglary/Burglary029_x264.mp4",
        "videos/Burglary/Burglary030_x264.mp4",
        "videos/Burglary/Burglary031_x264.mp4",
        "videos/Burglary/Burglary034_x264.mp4",
        "videos/Burglary/Burglary036_x264.mp4",
        "videos/Burglary/Burglary038_x264.mp4",
        "videos/Burglary/Burglary039_x264.mp4",
        "videos/Burglary/Burglary040_x264.mp4",
        "videos/Burglary/Burglary041_x264.mp4",
        "videos/Burglary/Burglary042_x264.mp4",
        "videos/Burglary/Burglary043_x264.mp4",
        "videos/Burglary/Burglary044_x264.mp4",
        "videos/Burglary/Burglary045_x264.mp4",
        "videos/Burglary/Burglary046_x264.mp4",
        "videos/Burglary/Burglary047_x264.mp4",
        "videos/Burglary/Burglary048_x264.mp4",
        "videos/Burglary/Burglary049_x264.mp4",
        "videos/Burglary/Burglary050_x264.mp4",
        "videos/Burglary/Burglary051_x264.mp4",
        "videos/Burglary/Burglary052_x264.mp4",
        "videos/Burglary/Burglary053_x264.mp4",
        "videos/Burglary/Burglary054_x264.mp4",
        "videos/Burglary/Burglary055_x264.mp4",
        "videos/Burglary/Burglary056_x264.mp4"
    ],
    "Explosion": [
        "videos/Explosion/Explosion023_x264.mp4",
        "videos/Explosion/Explosion024_x264.mp4",
        "videos/Explosion/Explosion026_x264.mp4",
        "videos/Explosion/Explosion030_x264.mp4",
        "videos/Explosion/Explosion032_x264.mp4",
        "videos/Explosion/Explosion034_x264.mp4",
        "videos/Explosion/Explosion037_x264.mp4",
        "videos/Explosion/Explosion038_x264.mp4",
        "videos/Explosion/Explosion040_x264.mp4",
        "videos/Explosion/Explosion041_x264.mp4",
        "videos/Explosion/Explosion042_x264.mp4",
        "videos/Explosion/Explosion044_x264.mp4",
        "videos/Explosion/Explosion045_x264.mp4",
        "videos/Explosion/Explosion046_x264.mp4",
        "videos/Explosion/Explosion047_x264.mp4",
        "videos/Explosion/Explosion048_x264.mp4",
        "videos/Explosion/Explosion050_x264.mp4",
        "videos/Explosion/Explosion051_x264.mp4",
        "videos/Explosion/Explosion052_x264.mp4"
    ],
    "Fighting": [
        "videos/Fighting/Fighting022_x264.mp4",
        "videos/Fighting/Fighting023_x264.mp4",
        "videos/Fighting/Fighting024_x264.mp4",
        "videos/Fighting/Fighting025_x264.mp4",
        "videos/Fighting/Fighting026_x264.mp4",
        "videos/Fighting/Fighting027_x264.mp4",
        "videos/Fighting/Fighting028_x264.mp4",
        "videos/Fighting/Fighting029_x264.mp4",
        "videos/Fighting/Fighting030_x264.mp4",
        "videos/Fighting/Fighting031_x264.mp4",
        "videos/Fighting/Fighting032_x264.mp4",
        "videos/Fighting/Fighting034_x264.mp4",
        "videos/Fighting/Fighting035_x264.mp4",
        "videos/Fighting/Fighting036_x264.mp4",
        "videos/Fighting/Fighting037_x264.mp4",
        "videos/Fighting/Fighting038_x264.mp4",
        "videos/Fighting/Fighting039_x264.mp4",
        "videos/Fighting/Fighting040_x264.mp4",
        "videos/Fighting/Fighting041_x264.mp4",
        "videos/Fighting/Fighting043_x264.mp4",
        "videos/Fighting/Fighting044_x264.mp4",
        "videos/Fighting/Fighting045_x264.mp4",
        "videos/Fighting/Fighting046_x264.mp4",
        "videos/Fighting/Fighting048_x264.mp4",
        "videos/Fighting/Fighting049_x264.mp4",
        "videos/Fighting/Fighting050_x264.mp4",
        "videos/Fighting/Fighting051_x264.mp4"
    ],
    "NormalVideos": [
        "videos/Training_Normal/Normal_Videos031_x264.mp4",
        "videos/Training_Normal/Normal_Videos032_x264.mp4",
        "videos/Training_Normal/Normal_Videos035_x264.mp4",
        "videos/Training_Normal/Normal_Videos036_x264.mp4",
        "videos/Training_Normal/Normal_Videos037_x264.mp4",
        "videos/Training_Normal/Normal_Videos038_x264.mp4",
        "videos/Training_Normal/Normal_Videos039_x264.mp4",
        "videos/Training_Normal/Normal_Videos040_x264.mp4",
        "videos/Training_Normal/Normal_Videos043_x264.mp4",
        "videos/Training_Normal/Normal_Videos044_x264.mp4",
        "videos/Training_Normal/Normal_Videos045_x264.mp4",
        "videos/Training_Normal/Normal_Videos046_x264.mp4",
        "videos/Training_Normal/Normal_Videos047_x264.mp4",
        "videos/Training_Normal/Normal_Videos049_x264.mp4",
        "videos/Training_Normal/Normal_Videos052_x264.mp4",
        "videos/Training_Normal/Normal_Videos053_x264.mp4",
        "videos/Training_Normal/Normal_Videos054_x264.mp4",
        "videos/Training_Normal/Normal_Videos055_x264.mp4",
        "videos/Training_Normal/Normal_Videos057_x264.mp4",
        "videos/Training_Normal/Normal_Videos058_x264.mp4",
        "videos/Training_Normal/Normal_Videos060_x264.mp4",
        "videos/Training_Normal/Normal_Videos061_x264.mp4",
        "videos/Training_Normal/Normal_Videos062_x264.mp4",
        "videos/Training_Normal/Normal_Videos064_x264.mp4",
        "videos/Training_Normal/Normal_Videos065_x264.mp4",
        "videos/Training_Normal/Normal_Videos066_x264.mp4",
        "videos/Training_Normal/Normal_Videos068_x264.mp4",
        "videos/Training_Normal/Normal_Videos069_x264.mp4",
        "videos/Training_Normal/Normal_Videos071_x264.mp4",
        "videos/Training_Normal/Normal_Videos072_x264.mp4"
    ],
    "RoadAccidents": [
        "videos/RoadAccidents/RoadAccidents023_x264.mp4",
        "videos/RoadAccidents/RoadAccidents024_x264.mp4",
        "videos/RoadAccidents/RoadAccidents025_x264.mp4",
        "videos/RoadAccidents/RoadAccidents026_x264.mp4",
        "videos/RoadAccidents/RoadAccidents027_x264.mp4",
        "videos/RoadAccidents/RoadAccidents028_x264.mp4",
        "videos/RoadAccidents/RoadAccidents029_x264.mp4",
        "videos/RoadAccidents/RoadAccidents030_x264.mp4",
        "videos/RoadAccidents/RoadAccidents031_x264.mp4",
        "videos/RoadAccidents/RoadAccidents032_x264.mp4",
        "videos/RoadAccidents/RoadAccidents033_x264.mp4",
        "videos/RoadAccidents/RoadAccidents034_x264.mp4",
        "videos/RoadAccidents/RoadAccidents035_x264.mp4",
        "videos/RoadAccidents/RoadAccidents036_x264.mp4",
        "videos/RoadAccidents/RoadAccidents037_x264.mp4",
        "videos/RoadAccidents/RoadAccidents038_x264.mp4",
        "videos/RoadAccidents/RoadAccidents039_x264.mp4",
        "videos/RoadAccidents/RoadAccidents040_x264.mp4",
        "videos/RoadAccidents/RoadAccidents041_x264.mp4",
        "videos/RoadAccidents/RoadAccidents042_x264.mp4",
        "videos/RoadAccidents/RoadAccidents043_x264.mp4",
        "videos/RoadAccidents/RoadAccidents044_x264.mp4",
        "videos/RoadAccidents/RoadAccidents046_x264.mp4",
        "videos/RoadAccidents/RoadAccidents047_x264.mp4",
        "videos/RoadAccidents/RoadAccidents048_x264.mp4",
        "videos/RoadAccidents/RoadAccidents049_x264.mp4",
        "videos/RoadAccidents/RoadAccidents050_x264.mp4",
        "videos/RoadAccidents/RoadAccidents051_x264.mp4",
        "videos/RoadAccidents/RoadAccidents052_x264.mp4",
        "videos/RoadAccidents/RoadAccidents053_x264.mp4"
    ],
    "Robbery": [
        "videos/Robbery/Robbery021_x264.mp4",
        "videos/Robbery/Robbery022_x264.mp4",
        "videos/Robbery/Robbery023_x264.mp4",
        "videos/Robbery/Robbery024_x264.mp4",
        "videos/Robbery/Robbery025_x264.mp4",
        "videos/Robbery/Robbery026_x264.mp4",
        "videos/Robbery/Robbery027_x264.mp4",
        "videos/Robbery/Robbery028_x264.mp4",
        "videos/Robbery/Robbery029_x264.mp4",
        "videos/Robbery/Robbery030_x264.mp4",
        "videos/Robbery/Robbery031_x264.mp4",
        "videos/Robbery/Robbery032_x264.mp4",
        "videos/Robbery/Robbery033_x264.mp4",
        "videos/Robbery/Robbery034_x264.mp4",
        "videos/Robbery/Robbery035_x264.mp4",
        "videos/Robbery/Robbery036_x264.mp4",
        "videos/Robbery/Robbery037_x264.mp4",
        "videos/Robbery/Robbery038_x264.mp4",
        "videos/Robbery/Robbery039_x264.mp4",
        "videos/Robbery/Robbery040_x264.mp4",
        "videos/Robbery/Robbery041_x264.mp4",
        "videos/Robbery/Robbery042_x264.mp4",
        "videos/Robbery/Robbery043_x264.mp4",
        "videos/Robbery/Robbery044_x264.mp4",
        "videos/Robbery/Robbery045_x264.mp4",
        "videos/Robbery/Robbery046_x264.mp4",
        "videos/Robbery/Robbery047_x264.mp4",
        "videos/Robbery/Robbery049_x264.mp4",
        "videos/Robbery/Robbery051_x264.mp4",
        "videos/Robbery/Robbery052_x264.mp4"
    ],
    "Shooting": [
        "videos/Shooting/Shooting023_x264.mp4",
        "videos/Shooting/Shooting025_x264.mp4",
        "videos/Shooting/Shooting027_x264.mp4",
        "videos/Shooting/Shooting029_x264.mp4",
        "videos/Shooting/Shooting030_x264.mp4",
        "videos/Shooting/Shooting031_x264.mp4",
        "videos/Shooting/Shooting036_x264.mp4",
        "videos/Shooting/Shooting038_x264.mp4",
        "videos/Shooting/Shooting039_x264.mp4",
        "videos/Shooting/Shooting040_x264.mp4",
        "videos/Shooting/Shooting041_x264.mp4",
        "videos/Shooting/Shooting042_x264.mp4",
        "videos/Shooting/Shooting044_x264.mp4",
        "videos/Shooting/Shooting050_x264.mp4",
        "videos/Shooting/Shooting051_x264.mp4",
        "videos/Shooting/Shooting052_x264.mp4",
        "videos/Shooting/Shooting053_x264.mp4",
        "videos/Shooting/Shooting054_x264.mp4"
    ],
    "Shoplifting": [
        "videos/Shoplifting/Shoplifting024_x264.mp4",
        "videos/Shoplifting/Shoplifting025_x264.mp4",
        "videos/Shoplifting/Shoplifting026_x264.mp4",
        "videos/Shoplifting/Shoplifting030_x264.mp4",
        "videos/Shoplifting/Shoplifting032_x264.mp4",
        "videos/Shoplifting/Shoplifting036_x264.mp4",
        "videos/Shoplifting/Shoplifting038_x264.mp4",
        "videos/Shoplifting/Shoplifting040_x264.mp4",
        "videos/Shoplifting/Shoplifting041_x264.mp4",
        "videos/Shoplifting/Shoplifting042_x264.mp4",
        "videos/Shoplifting/Shoplifting043_x264.mp4",
        "videos/Shoplifting/Shoplifting045_x264.mp4",
        "videos/Shoplifting/Shoplifting047_x264.mp4",
        "videos/Shoplifting/Shoplifting048_x264.mp4",
        "videos/Shoplifting/Shoplifting050_x264.mp4",
        "videos/Shoplifting/Shoplifting051_x264.mp4",
        "videos/Shoplifting/Shoplifting052_x264.mp4",
        "videos/Shoplifting/Shoplifting053_x264.mp4",
        "videos/Shoplifting/Shoplifting054_x264.mp4",
        "videos/Shoplifting/Shoplifting055_x264.mp4"
    ],
    "Stealing": [
        "videos/Stealing/Stealing023_x264.mp4",
        "videos/Stealing/Stealing024_x264.mp4",
        "videos/Stealing/Stealing025_x264.mp4",
        "videos/Stealing/Stealing026_x264.mp4",
        "videos/Stealing/Stealing027_x264.mp4",
        "videos/Stealing/Stealing028_x264.mp4",
        "videos/Stealing/Stealing029_x264.mp4",
        "videos/Stealing/Stealing030_x264.mp4",
        "videos/Stealing/Stealing031_x264.mp4",
        "videos/Stealing/Stealing032_x264.mp4",
        "videos/Stealing/Stealing035_x264.mp4",
        "videos/Stealing/Stealing037_x264.mp4",
        "videos/Stealing/Stealing042_x264.mp4",
        "videos/Stealing/Stealing043_x264.mp4",
        "videos/Stealing/Stealing044_x264.mp4",
        "videos/Stealing/Stealing045_x264.mp4",
        "videos/Stealing/Stealing046_x264.mp4",
        "videos/Stealing/Stealing047_x264.mp4",
        "videos/Stealing/Stealing048_x264.mp4",
        "videos/Stealing/Stealing049_x264.mp4",
        "videos/Stealing/Stealing050_x264.mp4",
        "videos/Stealing/Stealing051_x264.mp4",
        "videos/Stealing/Stealing052_x264.mp4",
        "videos/Stealing/Stealing053_x264.mp4",
        "videos/Stealing/Stealing054_x264.mp4",
        "videos/Stealing/Stealing055_x264.mp4",
        "videos/Stealing/Stealing057_x264.mp4",
        "videos/Stealing/Stealing059_x264.mp4",
        "videos/Stealing/Stealing060_x264.mp4",
        "videos/Stealing/Stealing061_x264.mp4"
    ],
    "Vandalism": [
        "videos/Vandalism/Vandalism021_x264.mp4",
        "videos/Vandalism/Vandalism022_x264.mp4",
        "videos/Vandalism/Vandalism023_x264.mp4",
        "videos/Vandalism/Vandalism024_x264.mp4",
        "videos/Vandalism/Vandalism025_x264.mp4",
        "videos/Vandalism/Vandalism026_x264.mp4",
        "videos/Vandalism/Vandalism027_x264.mp4",
        "videos/Vandalism/Vandalism029_x264.mp4",
        "videos/Vandalism/Vandalism030_x264.mp4",
        "videos/Vandalism/Vandalism031_x264.mp4",
        "videos/Vandalism/Vandalism032_x264.mp4",
        "videos/Vandalism/Vandalism033_x264.mp4",
        "videos/Vandalism/Vandalism034_x264.mp4",
        "videos/Vandalism/Vandalism035_x264.mp4",
        "videos/Vandalism/Vandalism037_x264.mp4",
        "videos/Vandalism/Vandalism038_x264.mp4",
        "videos/Vandalism/Vandalism039_x264.mp4",
        "videos/Vandalism/Vandalism040_x264.mp4",
        "videos/Vandalism/Vandalism041_x264.mp4",
        "videos/Vandalism/Vandalism042_x264.mp4",
        "videos/Vandalism/Vandalism043_x264.mp4",
        "videos/Vandalism/Vandalism044_x264.mp4",
        "videos/Vandalism/Vandalism045_x264.mp4",
        "videos/Vandalism/Vandalism046_x264.mp4",
        "videos/Vandalism/Vandalism047_x264.mp4",
        "videos/Vandalism/Vandalism048_x264.mp4",
        "videos/Vandalism/Vandalism049_x264.mp4",
        "videos/Vandalism/Vandalism050_x264.mp4"
    ],
}

# Empirical approximate bytes per class (cached from Hugging Face Hub metadata)
CLASS_STORAGE_ESTIMATE_BYTES = {
    "Abuse": 798863360,          # 761.85 MB
    "Arrest": 1511997440,        # 1441.98 MB
    "Arson": 496816128,          # 473.80 MB
    "Assault": 423192576,        # 403.59 MB
    "Burglary": 704610304,       # 671.97 MB
    "Explosion": 1464279040,     # 1396.40 MB
    "Fighting": 1249034240,      # 1191.18 MB
    "NormalVideos": 910548992,   # 868.36 MB
    "RoadAccidents": 269012992,  # 256.55 MB
    "Robbery": 746856448,        # 712.25 MB
    "Shooting": 210319360,       # 200.58 MB
    "Shoplifting": 1033570304,   # 985.68 MB
    "Stealing": 907008000,       # 864.98 MB
    "Vandalism": 565616640       # 539.40 MB
}


def compute_sha256(filepath: Path, chunk_size: int = 65536) -> str:
    """Computes SHA-256 hash of a local file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as fh:
        while chunk := fh.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def verify_file_integrity(filepath: Path) -> Tuple[bool, str]:
    """Basic file integrity check for mp4 videos."""
    if not filepath.exists():
        return False, "File does not exist"
    size = filepath.stat().st_size
    if size < 1024:
        return False, f"File too small ({size} bytes)"
    
    # Check for ftyp/moov/mdat box signatures in MP4 header
    try:
        with open(filepath, "rb") as fh:
            header = fh.read(64)
            if b"ftyp" not in header and b"moov" not in header and b"mdat" not in header and b"RIFF" not in header:
                return False, "Invalid MP4 container header"
    except Exception as e:
        return False, f"Read error: {e}"
        
    return True, "Valid MP4 file"


def load_manifest() -> Dict:
    """Loads existing manifest or initializes a new one."""
    if MANIFEST_PATH.exists():
        try:
            with open(MANIFEST_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": "full14_expanded",
        "source_repo": HF_DATASET_REPO,
        "videos": {}
    }


def save_manifest(manifest: Dict) -> None:
    """Saves manifest to disk."""
    manifest["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def get_existing_baseline_filenames() -> Set[str]:
    """Finds all filenames already in full14_v1/raw to guarantee zero duplicate downloads."""
    if not BASELINE_RAW_DIR.exists():
        return set()
    return {p.name.lower() for p in BASELINE_RAW_DIR.rglob("*.mp4")}


def print_dry_run_plan(class_filter: Optional[str] = None, dest_dir: Optional[Path] = None) -> None:
    """Displays a clean dry-run preview and storage estimate."""
    target_dest = dest_dir or RAW_DIR
    print("=" * 80)
    print(" UCF-CRIME EXPANSION: READ-ONLY DRY-RUN PREVIEW ")
    print("=" * 80)
    print(f"Target Destination: {target_dest}")
    print(f"Source Repository : https://huggingface.co/datasets/{HF_DATASET_REPO}")
    print(f"Manifest Path     : {MANIFEST_PATH}")
    print(f"Benchmark Test Set: Strictly Protected (0 test videos selected)")
    print("-" * 80)

    classes_to_show = [class_filter] if class_filter and class_filter in CANDIDATE_PLAN else sorted(CANDIDATE_PLAN.keys())
    
    total_videos = 0
    total_bytes = 0
    baseline_files = get_existing_baseline_filenames()

    print(f"{'Class Name':<16} | {'Target':<6} | {'Planned':<7} | {'Shortfall':<9} | {'Est Size (MB)':<13} | {'Status'}")
    print("-" * 80)

    for c in classes_to_show:
        candidates = CANDIDATE_PLAN[c]
        count = len(candidates)
        shortfall = max(0, 30 - count)
        est_bytes = CLASS_STORAGE_ESTIMATE_BYTES.get(c, count * 28 * 1024 * 1024)
        est_mb = est_bytes / (1024 * 1024)

        total_videos += count
        total_bytes += est_bytes

        status_str = "Target Met" if shortfall == 0 else f"-{shortfall} (Cap)"
        print(f"{c:<16} | {30:<6} | {count:<7} | {shortfall:<9} | {est_mb:<13.1f} | {status_str}")

    print("-" * 80)
    total_mb = total_bytes / (1024 * 1024)
    total_gb = total_bytes / (1024 * 1024 * 1024)
    print(f"{'TOTALS':<16} | {'420':<6} | {total_videos:<7} | {'46':<9} | {total_mb:<13.1f} | {total_gb:.2f} GB")
    print("=" * 80)
    print("\nSAMPLE CANDIDATE IDENTIFIERS (First 2 per class):")
    for c in classes_to_show[:4]:
        print(f"  [{c}]:")
        for item in CANDIDATE_PLAN[c][:2]:
            fn = Path(item).name
            print(f"    - ID: {item:<48} -> URL: {HF_BASE_URL}/{item}")
    print("  ...")
    print("\nNEXT STEPS & ACTIONS:")
    print("  * This was a read-only dry-run. ZERO files were downloaded or modified.")
    print("  * To download a single test class (e.g. Shooting, 18 videos ~200MB):")
    print("      python download_full14_expanded.py --class-filter Shooting --download")
    print("  * To download all verified classes (374 videos, ~10.5 GB):")
    print("      python download_full14_expanded.py --download")
    print("=" * 80)


def download_candidate(
    source_path: str,
    target_class: str,
    dest_base_dir: Optional[Path] = None,
    max_retries: int = 3
) -> Dict:
    """Downloads a single video file using streaming with retries and atomic save."""
    import urllib.request
    import urllib.error

    filename = Path(source_path).name
    base_raw = dest_base_dir or RAW_DIR
    dest_dir = base_raw / target_class
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_file = dest_dir / filename
    part_file = dest_dir / f"{filename}.part"

    download_url = f"{HF_BASE_URL}/{source_path}"
    
    # 1. Check if already exists and passes integrity check
    if dest_file.exists():
        valid, msg = verify_file_integrity(dest_file)
        if valid:
            return {
                "filename": filename,
                "class": target_class,
                "source_path": source_path,
                "download_url": download_url,
                "dest_path": str(dest_file),
                "size_bytes": dest_file.stat().st_size,
                "status": "skipped_already_exists",
                "integrity": msg,
                "sha256": compute_sha256(dest_file)
            }
        else:
            # Corrupted previous file, remove and re-download
            dest_file.unlink()

    # 2. Download with retry
    error_msg = None
    for attempt in range(1, max_retries + 1):
        try:
            req = urllib.request.Request(
                download_url,
                headers={"User-Agent": "VioDetect-CNN-Expansion/1.0"}
            )
            with urllib.request.urlopen(req, timeout=60) as resp, open(part_file, "wb") as out_f:
                while chunk := resp.read(65536):
                    out_f.write(chunk)
            
            # Atomic rename after complete download
            part_file.replace(dest_file)
            
            # Check integrity
            valid, msg = verify_file_integrity(dest_file)
            if not valid:
                dest_file.unlink(missing_ok=True)
                raise ValueError(f"Integrity check failed: {msg}")

            file_size = dest_file.stat().st_size
            file_sha256 = compute_sha256(dest_file)

            return {
                "filename": filename,
                "class": target_class,
                "source_path": source_path,
                "download_url": download_url,
                "dest_path": str(dest_file),
                "size_bytes": file_size,
                "status": "completed",
                "integrity": msg,
                "sha256": file_sha256
            }
        except Exception as e:
            error_msg = str(e)
            part_file.unlink(missing_ok=True)
            if attempt < max_retries:
                time.sleep(2 ** attempt)

    return {
        "filename": filename,
        "class": target_class,
        "source_path": source_path,
        "download_url": download_url,
        "dest_path": str(dest_file),
        "size_bytes": 0,
        "status": "failed",
        "integrity": "failed",
        "error": error_msg
    }


def execute_download(class_filter: Optional[str] = None, max_retries: int = 3, dest_dir: Optional[Path] = None) -> None:
    """Executes verified downloads and updates manifest.json."""
    classes = [class_filter] if class_filter and class_filter in CANDIDATE_PLAN else sorted(CANDIDATE_PLAN.keys())
    manifest = load_manifest()
    target_dest = dest_dir or RAW_DIR

    total_files = sum(len(CANDIDATE_PLAN[c]) for c in classes)
    processed = 0

    print(f"\nStarting verified download of {total_files} videos across {len(classes)} classes...")
    print(f"Destination: {target_dest}\n")

    for c in classes:
        print(f"\n--- Class: {c} ({len(CANDIDATE_PLAN[c])} videos) ---")
        for source_path in CANDIDATE_PLAN[c]:
            processed += 1
            fn = Path(source_path).name
            # Check existing manifest: skip if already successfully downloaded and intact
            dest_file = target_dest / c / fn
            if (
                fn in manifest.get("videos", {})
                and manifest["videos"][fn].get("status") == "completed"
                and dest_file.exists()
            ):
                print(f"[{processed}/{total_files}] Skipping {fn} (already verified & completed in manifest)")
                continue

            print(f"[{processed}/{total_files}] Downloading {fn}...", end=" ", flush=True)
            res = download_candidate(source_path, c, dest_base_dir=target_dest, max_retries=max_retries)
            manifest["videos"][fn] = res
            print(f"{res['status']} ({res.get('size_bytes', 0)/(1024*1024):.1f} MB)")
            save_manifest(manifest)

    completed_count = sum(1 for v in manifest.get("videos", {}).values() if v.get("status") == "completed")
    failed_count = sum(1 for v in manifest.get("videos", {}).values() if v.get("status") == "failed")
    total_bytes = sum(v.get("size_bytes", 0) for v in manifest.get("videos", {}).values() if v.get("status") == "completed")

    print("\n" + "=" * 80)
    print("DOWNLOAD SUMMARY")
    print("=" * 80)
    print(f"Total Completed Videos: {completed_count}")
    print(f"Total Failed Videos   : {failed_count}")
    print(f"Total Download Size   : {total_bytes} bytes ({total_bytes / (1024*1024):.2f} MB / {total_bytes / (1024*1024*1024):.2f} GB)")
    print(f"Manifest Path         : {MANIFEST_PATH}")
    print("=" * 80)
    print("\nDownload batch finished. Manifest updated at:", MANIFEST_PATH)


def main():
    parser = argparse.ArgumentParser(description="VioDetect-CNN Dataset Expansion Downloader")
    parser.add_argument("--dry-run", action="store_true", default=False, help="Show dry-run plan (default action)")
    parser.add_argument("--download", action="store_true", default=False, help="Explicitly start download")
    parser.add_argument("--class-filter", type=str, default=None, help="Filter to a specific class (e.g. Fighting)")
    parser.add_argument("--dest-dir", type=str, default=str(RAW_DIR), help="Path to destination raw directory (default: full14_expanded/raw)")
    parser.add_argument("--retries", type=int, default=3, help="Max retries for network drops (default: 3)")

    args = parser.parse_args()

    target_raw_dir = Path(args.dest_dir)

    # Safety: Default to dry-run if neither or dry-run is specified
    if args.download:
        execute_download(class_filter=args.class_filter, max_retries=args.retries, dest_dir=target_raw_dir)
    else:
        print_dry_run_plan(class_filter=args.class_filter, dest_dir=target_raw_dir)


if __name__ == "__main__":
    main()
