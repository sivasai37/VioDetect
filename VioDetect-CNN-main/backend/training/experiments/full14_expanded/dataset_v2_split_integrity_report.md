# VioDetect-CNN: Dataset V2 Split Integrity Verification Report

> **Audit Target**: `backend/training/experiments/full14_expanded/dataset_v2/`  
> **Ground Truth Source**: `backend/training/experiments/temporal_gru_v1/manifest.json`  
> **Audit Type**: Exhaustive split adherence, leakage verification, and source-level cross-reference  
> **Integrity Verdict**: **PASS (SPLIT INTEGRITY FULLY RESTORED)**  

---

## 1. Split Allocation Verification Matrix

| Source Collection | Official Dataset Role | Training Videos | Validation Videos | Test Videos | Total Videos |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `baseline_full14_v1` | Pre-existing 280-video corpus | 195 | 42 | 43 | **280** |
| `expanded_full14_expanded` | UCF-Crime Anomaly_Train additions | 374 | 0 | 0 | **374** |
| **Grand Total** | **Dataset V2 Complete** | **569** | **42** | **43** | **654** |

### Baseline Partition Preservation Rate
- Original Baseline Training (195 videos): **195 / 195 preserved in Train (100.0%)**
- Original Baseline Validation (42 videos): **42 / 42 preserved in Validation (100.0%)**
- Original Baseline Testing (43 videos): **43 / 43 preserved in Test (100.0%)**
- **Test-to-Train Leakage**: **0 videos (0.0%)**
- **Validation-to-Train Leakage**: **0 videos (0.0%)**

### Expanded Video Assignment Rate
- UCF-Crime Anomaly_Train (374 videos): **374 / 374 assigned to Train (100.0%)**
- Training Videos in Validation: **0 videos (0.0%)**
- Training Videos in Test: **0 videos (0.0%)**

---

## 2. Complete Roster of Baseline Videos and Validated Assignments (280 Videos)

| # | Video Filename | Class | Authoritative Baseline Split | Dataset V2 Split | Verification Status |
| :-: | :--- | :--- | :---: | :---: | :---: |
| 1 | `Abuse001_x264.mp4` | Abuse | test | test | **VERIFIED MATCH** |
| 2 | `Abuse002_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 3 | `Abuse003_x264.mp4` | Abuse | validation | validation | **VERIFIED MATCH** |
| 4 | `Abuse004_x264.mp4` | Abuse | test | test | **VERIFIED MATCH** |
| 5 | `Abuse005_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 6 | `Abuse006_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 7 | `Abuse007_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 8 | `Abuse008_x264.mp4` | Abuse | validation | validation | **VERIFIED MATCH** |
| 9 | `Abuse009_x264.mp4` | Abuse | test | test | **VERIFIED MATCH** |
| 10 | `Abuse010_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 11 | `Abuse011_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 12 | `Abuse012_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 13 | `Abuse013_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 14 | `Abuse014_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 15 | `Abuse015_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 16 | `Abuse016_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 17 | `Abuse017_x264.mp4` | Abuse | validation | validation | **VERIFIED MATCH** |
| 18 | `Abuse018_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 19 | `Abuse019_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 20 | `Abuse020_x264.mp4` | Abuse | train | train | **VERIFIED MATCH** |
| 21 | `Arrest001_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 22 | `Arrest002_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 23 | `Arrest003_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 24 | `Arrest004_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 25 | `Arrest005_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 26 | `Arrest006_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 27 | `Arrest007_x264.mp4` | Arrest | test | test | **VERIFIED MATCH** |
| 28 | `Arrest008_x264.mp4` | Arrest | validation | validation | **VERIFIED MATCH** |
| 29 | `Arrest009_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 30 | `Arrest010_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 31 | `Arrest011_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 32 | `Arrest012_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 33 | `Arrest013_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 34 | `Arrest014_x264.mp4` | Arrest | validation | validation | **VERIFIED MATCH** |
| 35 | `Arrest015_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 36 | `Arrest016_x264.mp4` | Arrest | validation | validation | **VERIFIED MATCH** |
| 37 | `Arrest017_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 38 | `Arrest018_x264.mp4` | Arrest | test | test | **VERIFIED MATCH** |
| 39 | `Arrest019_x264.mp4` | Arrest | train | train | **VERIFIED MATCH** |
| 40 | `Arrest020_x264.mp4` | Arrest | test | test | **VERIFIED MATCH** |
| 41 | `Arson001_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 42 | `Arson002_x264.mp4` | Arson | validation | validation | **VERIFIED MATCH** |
| 43 | `Arson003_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 44 | `Arson005_x264.mp4` | Arson | test | test | **VERIFIED MATCH** |
| 45 | `Arson006_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 46 | `Arson007_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 47 | `Arson008_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 48 | `Arson009_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 49 | `Arson010_x264.mp4` | Arson | validation | validation | **VERIFIED MATCH** |
| 50 | `Arson011_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 51 | `Arson012_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 52 | `Arson013_x264.mp4` | Arson | test | test | **VERIFIED MATCH** |
| 53 | `Arson014_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 54 | `Arson015_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 55 | `Arson016_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 56 | `Arson017_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 57 | `Arson018_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 58 | `Arson019_x264.mp4` | Arson | validation | validation | **VERIFIED MATCH** |
| 59 | `Arson020_x264.mp4` | Arson | test | test | **VERIFIED MATCH** |
| 60 | `Arson021_x264.mp4` | Arson | train | train | **VERIFIED MATCH** |
| 61 | `Assault001_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 62 | `Assault002_x264.mp4` | Assault | test | test | **VERIFIED MATCH** |
| 63 | `Assault003_x264.mp4` | Assault | test | test | **VERIFIED MATCH** |
| 64 | `Assault004_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 65 | `Assault005_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 66 | `Assault006_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 67 | `Assault007_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 68 | `Assault008_x264.mp4` | Assault | test | test | **VERIFIED MATCH** |
| 69 | `Assault009_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 70 | `Assault010_x264.mp4` | Assault | validation | validation | **VERIFIED MATCH** |
| 71 | `Assault011_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 72 | `Assault012_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 73 | `Assault013_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 74 | `Assault014_x264.mp4` | Assault | validation | validation | **VERIFIED MATCH** |
| 75 | `Assault015_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 76 | `Assault016_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 77 | `Assault017_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 78 | `Assault018_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 79 | `Assault019_x264.mp4` | Assault | train | train | **VERIFIED MATCH** |
| 80 | `Assault020_x264.mp4` | Assault | validation | validation | **VERIFIED MATCH** |
| 81 | `Burglary001_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 82 | `Burglary002_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 83 | `Burglary003_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 84 | `Burglary004_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 85 | `Burglary005_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 86 | `Burglary006_x264.mp4` | Burglary | test | test | **VERIFIED MATCH** |
| 87 | `Burglary007_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 88 | `Burglary008_x264.mp4` | Burglary | validation | validation | **VERIFIED MATCH** |
| 89 | `Burglary009_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 90 | `Burglary010_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 91 | `Burglary011_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 92 | `Burglary012_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 93 | `Burglary013_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 94 | `Burglary014_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 95 | `Burglary015_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 96 | `Burglary016_x264.mp4` | Burglary | train | train | **VERIFIED MATCH** |
| 97 | `Burglary017_x264.mp4` | Burglary | validation | validation | **VERIFIED MATCH** |
| 98 | `Burglary018_x264.mp4` | Burglary | test | test | **VERIFIED MATCH** |
| 99 | `Burglary019_x264.mp4` | Burglary | validation | validation | **VERIFIED MATCH** |
| 100 | `Burglary020_x264.mp4` | Burglary | test | test | **VERIFIED MATCH** |
| 101 | `Explosion001_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 102 | `Explosion002_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 103 | `Explosion003_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 104 | `Explosion004_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 105 | `Explosion005_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 106 | `Explosion006_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 107 | `Explosion007_x264.mp4` | Explosion | test | test | **VERIFIED MATCH** |
| 108 | `Explosion008_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 109 | `Explosion009_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 110 | `Explosion010_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 111 | `Explosion011_x264.mp4` | Explosion | test | test | **VERIFIED MATCH** |
| 112 | `Explosion012_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 113 | `Explosion013_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 114 | `Explosion014_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 115 | `Explosion015_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 116 | `Explosion016_x264.mp4` | Explosion | validation | validation | **VERIFIED MATCH** |
| 117 | `Explosion017_x264.mp4` | Explosion | validation | validation | **VERIFIED MATCH** |
| 118 | `Explosion018_x264.mp4` | Explosion | train | train | **VERIFIED MATCH** |
| 119 | `Explosion019_x264.mp4` | Explosion | test | test | **VERIFIED MATCH** |
| 120 | `Explosion020_x264.mp4` | Explosion | validation | validation | **VERIFIED MATCH** |
| 121 | `Fighting002_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 122 | `Fighting003_x264.mp4` | Fighting | validation | validation | **VERIFIED MATCH** |
| 123 | `Fighting004_x264.mp4` | Fighting | validation | validation | **VERIFIED MATCH** |
| 124 | `Fighting005_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 125 | `Fighting006_x264.mp4` | Fighting | test | test | **VERIFIED MATCH** |
| 126 | `Fighting007_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 127 | `Fighting008_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 128 | `Fighting009_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 129 | `Fighting010_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 130 | `Fighting011_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 131 | `Fighting012_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 132 | `Fighting013_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 133 | `Fighting014_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 134 | `Fighting015_x264.mp4` | Fighting | validation | validation | **VERIFIED MATCH** |
| 135 | `Fighting016_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 136 | `Fighting017_x264.mp4` | Fighting | test | test | **VERIFIED MATCH** |
| 137 | `Fighting018_x264.mp4` | Fighting | test | test | **VERIFIED MATCH** |
| 138 | `Fighting019_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 139 | `Fighting020_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 140 | `Fighting021_x264.mp4` | Fighting | train | train | **VERIFIED MATCH** |
| 141 | `Normal_Videos001_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 142 | `Normal_Videos002_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 143 | `Normal_Videos004_x264.mp4` | NormalVideos | test | test | **VERIFIED MATCH** |
| 144 | `Normal_Videos005_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 145 | `Normal_Videos007_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 146 | `Normal_Videos008_x264.mp4` | NormalVideos | validation | validation | **VERIFIED MATCH** |
| 147 | `Normal_Videos009_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 148 | `Normal_Videos011_x264.mp4` | NormalVideos | test | test | **VERIFIED MATCH** |
| 149 | `Normal_Videos012_x264.mp4` | NormalVideos | validation | validation | **VERIFIED MATCH** |
| 150 | `Normal_Videos013_x264.mp4` | NormalVideos | test | test | **VERIFIED MATCH** |
| 151 | `Normal_Videos016_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 152 | `Normal_Videos017_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 153 | `Normal_Videos020_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 154 | `Normal_Videos021_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 155 | `Normal_Videos022_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 156 | `Normal_Videos023_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 157 | `Normal_Videos026_x264.mp4` | NormalVideos | test | test | **VERIFIED MATCH** |
| 158 | `Normal_Videos028_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 159 | `Normal_Videos029_x264.mp4` | NormalVideos | train | train | **VERIFIED MATCH** |
| 160 | `Normal_Videos030_x264.mp4` | NormalVideos | validation | validation | **VERIFIED MATCH** |
| 161 | `RoadAccidents001_x264.mp4` | RoadAccidents | validation | validation | **VERIFIED MATCH** |
| 162 | `RoadAccidents002_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 163 | `RoadAccidents003_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 164 | `RoadAccidents004_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 165 | `RoadAccidents005_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 166 | `RoadAccidents006_x264.mp4` | RoadAccidents | test | test | **VERIFIED MATCH** |
| 167 | `RoadAccidents007_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 168 | `RoadAccidents008_x264.mp4` | RoadAccidents | validation | validation | **VERIFIED MATCH** |
| 169 | `RoadAccidents009_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 170 | `RoadAccidents010_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 171 | `RoadAccidents011_x264.mp4` | RoadAccidents | validation | validation | **VERIFIED MATCH** |
| 172 | `RoadAccidents012_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 173 | `RoadAccidents013_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 174 | `RoadAccidents014_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 175 | `RoadAccidents015_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 176 | `RoadAccidents016_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 177 | `RoadAccidents017_x264.mp4` | RoadAccidents | test | test | **VERIFIED MATCH** |
| 178 | `RoadAccidents018_x264.mp4` | RoadAccidents | test | test | **VERIFIED MATCH** |
| 179 | `RoadAccidents019_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 180 | `RoadAccidents020_x264.mp4` | RoadAccidents | train | train | **VERIFIED MATCH** |
| 181 | `Robbery001_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 182 | `Robbery002_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 183 | `Robbery003_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 184 | `Robbery004_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 185 | `Robbery005_x264.mp4` | Robbery | test | test | **VERIFIED MATCH** |
| 186 | `Robbery006_x264.mp4` | Robbery | validation | validation | **VERIFIED MATCH** |
| 187 | `Robbery007_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 188 | `Robbery008_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 189 | `Robbery009_x264.mp4` | Robbery | validation | validation | **VERIFIED MATCH** |
| 190 | `Robbery010_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 191 | `Robbery011_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 192 | `Robbery012_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 193 | `Robbery013_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 194 | `Robbery014_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 195 | `Robbery015_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 196 | `Robbery016_x264.mp4` | Robbery | test | test | **VERIFIED MATCH** |
| 197 | `Robbery017_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 198 | `Robbery018_x264.mp4` | Robbery | test | test | **VERIFIED MATCH** |
| 199 | `Robbery019_x264.mp4` | Robbery | validation | validation | **VERIFIED MATCH** |
| 200 | `Robbery020_x264.mp4` | Robbery | train | train | **VERIFIED MATCH** |
| 201 | `Shooting001_x264.mp4` | Shooting | validation | validation | **VERIFIED MATCH** |
| 202 | `Shooting002_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 203 | `Shooting003_x264.mp4` | Shooting | validation | validation | **VERIFIED MATCH** |
| 204 | `Shooting004_x264.mp4` | Shooting | test | test | **VERIFIED MATCH** |
| 205 | `Shooting005_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 206 | `Shooting006_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 207 | `Shooting007_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 208 | `Shooting008_x264.mp4` | Shooting | test | test | **VERIFIED MATCH** |
| 209 | `Shooting009_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 210 | `Shooting010_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 211 | `Shooting011_x264.mp4` | Shooting | validation | validation | **VERIFIED MATCH** |
| 212 | `Shooting012_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 213 | `Shooting013_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 214 | `Shooting014_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 215 | `Shooting015_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 216 | `Shooting017_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 217 | `Shooting018_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 218 | `Shooting019_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 219 | `Shooting020_x264.mp4` | Shooting | test | test | **VERIFIED MATCH** |
| 220 | `Shooting021_x264.mp4` | Shooting | train | train | **VERIFIED MATCH** |
| 221 | `Shoplifting001_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 222 | `Shoplifting003_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 223 | `Shoplifting004_x264.mp4` | Shoplifting | test | test | **VERIFIED MATCH** |
| 224 | `Shoplifting005_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 225 | `Shoplifting006_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 226 | `Shoplifting007_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 227 | `Shoplifting008_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 228 | `Shoplifting009_x264.mp4` | Shoplifting | validation | validation | **VERIFIED MATCH** |
| 229 | `Shoplifting010_x264.mp4` | Shoplifting | validation | validation | **VERIFIED MATCH** |
| 230 | `Shoplifting012_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 231 | `Shoplifting013_x264.mp4` | Shoplifting | test | test | **VERIFIED MATCH** |
| 232 | `Shoplifting014_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 233 | `Shoplifting015_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 234 | `Shoplifting016_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 235 | `Shoplifting017_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 236 | `Shoplifting018_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 237 | `Shoplifting019_x264.mp4` | Shoplifting | test | test | **VERIFIED MATCH** |
| 238 | `Shoplifting020_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 239 | `Shoplifting021_x264.mp4` | Shoplifting | train | train | **VERIFIED MATCH** |
| 240 | `Shoplifting022_x264.mp4` | Shoplifting | validation | validation | **VERIFIED MATCH** |
| 241 | `Stealing002_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 242 | `Stealing003_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 243 | `Stealing004_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 244 | `Stealing006_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 245 | `Stealing007_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 246 | `Stealing008_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 247 | `Stealing009_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 248 | `Stealing010_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 249 | `Stealing011_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 250 | `Stealing012_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 251 | `Stealing013_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 252 | `Stealing014_x264.mp4` | Stealing | test | test | **VERIFIED MATCH** |
| 253 | `Stealing015_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 254 | `Stealing016_x264.mp4` | Stealing | test | test | **VERIFIED MATCH** |
| 255 | `Stealing017_x264.mp4` | Stealing | validation | validation | **VERIFIED MATCH** |
| 256 | `Stealing018_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 257 | `Stealing019_x264.mp4` | Stealing | validation | validation | **VERIFIED MATCH** |
| 258 | `Stealing020_x264.mp4` | Stealing | validation | validation | **VERIFIED MATCH** |
| 259 | `Stealing021_x264.mp4` | Stealing | train | train | **VERIFIED MATCH** |
| 260 | `Stealing022_x264.mp4` | Stealing | test | test | **VERIFIED MATCH** |
| 261 | `Vandalism001_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 262 | `Vandalism002_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 263 | `Vandalism003_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 264 | `Vandalism004_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 265 | `Vandalism005_x264.mp4` | Vandalism | test | test | **VERIFIED MATCH** |
| 266 | `Vandalism006_x264.mp4` | Vandalism | validation | validation | **VERIFIED MATCH** |
| 267 | `Vandalism007_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 268 | `Vandalism008_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 269 | `Vandalism009_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 270 | `Vandalism010_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 271 | `Vandalism011_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 272 | `Vandalism012_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 273 | `Vandalism013_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 274 | `Vandalism014_x264.mp4` | Vandalism | validation | validation | **VERIFIED MATCH** |
| 275 | `Vandalism015_x264.mp4` | Vandalism | test | test | **VERIFIED MATCH** |
| 276 | `Vandalism016_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 277 | `Vandalism017_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 278 | `Vandalism018_x264.mp4` | Vandalism | test | test | **VERIFIED MATCH** |
| 279 | `Vandalism019_x264.mp4` | Vandalism | train | train | **VERIFIED MATCH** |
| 280 | `Vandalism020_x264.mp4` | Vandalism | validation | validation | **VERIFIED MATCH** |

---

## 3. Complete Roster of Expanded Videos and Validated Assignments (374 Videos)

| # | Video Filename | Class | Official UCF-Crime Origin | Dataset V2 Split | Compliance Status |
| :-: | :--- | :--- | :---: | :---: | :---: |
| 1 | `Abuse021_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 2 | `Abuse022_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 3 | `Abuse023_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 4 | `Abuse024_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 5 | `Abuse025_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 6 | `Abuse026_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 7 | `Abuse027_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 8 | `Abuse029_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 9 | `Abuse031_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 10 | `Abuse032_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 11 | `Abuse033_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 12 | `Abuse034_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 13 | `Abuse035_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 14 | `Abuse036_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 15 | `Abuse037_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 16 | `Abuse038_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 17 | `Abuse039_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 18 | `Abuse040_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 19 | `Abuse041_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 20 | `Abuse042_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 21 | `Abuse043_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 22 | `Abuse044_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 23 | `Abuse045_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 24 | `Abuse046_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 25 | `Abuse047_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 26 | `Abuse048_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 27 | `Abuse049_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 28 | `Abuse050_x264.mp4` | Abuse | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 29 | `Arrest021_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 30 | `Arrest022_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 31 | `Arrest023_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 32 | `Arrest025_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 33 | `Arrest026_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 34 | `Arrest027_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 35 | `Arrest028_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 36 | `Arrest029_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 37 | `Arrest031_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 38 | `Arrest032_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 39 | `Arrest033_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 40 | `Arrest034_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 41 | `Arrest035_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 42 | `Arrest036_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 43 | `Arrest037_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 44 | `Arrest038_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 45 | `Arrest040_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 46 | `Arrest041_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 47 | `Arrest042_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 48 | `Arrest043_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 49 | `Arrest044_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 50 | `Arrest046_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 51 | `Arrest047_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 52 | `Arrest048_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 53 | `Arrest049_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 54 | `Arrest050_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 55 | `Arrest051_x264.mp4` | Arrest | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 56 | `Arson023_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 57 | `Arson024_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 58 | `Arson025_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 59 | `Arson026_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 60 | `Arson027_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 61 | `Arson028_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 62 | `Arson029_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 63 | `Arson030_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 64 | `Arson031_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 65 | `Arson032_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 66 | `Arson034_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 67 | `Arson036_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 68 | `Arson037_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 69 | `Arson038_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 70 | `Arson039_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 71 | `Arson040_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 72 | `Arson042_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 73 | `Arson044_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 74 | `Arson045_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 75 | `Arson046_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 76 | `Arson047_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 77 | `Arson048_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 78 | `Arson049_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 79 | `Arson050_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 80 | `Arson051_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 81 | `Arson052_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 82 | `Arson053_x264.mp4` | Arson | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 83 | `Assault022_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 84 | `Assault023_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 85 | `Assault024_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 86 | `Assault025_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 87 | `Assault026_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 88 | `Assault027_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 89 | `Assault028_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 90 | `Assault029_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 91 | `Assault030_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 92 | `Assault031_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 93 | `Assault032_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 94 | `Assault033_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 95 | `Assault034_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 96 | `Assault035_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 97 | `Assault036_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 98 | `Assault037_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 99 | `Assault038_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 100 | `Assault039_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 101 | `Assault040_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 102 | `Assault041_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 103 | `Assault042_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 104 | `Assault044_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 105 | `Assault045_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 106 | `Assault046_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 107 | `Assault047_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 108 | `Assault048_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 109 | `Assault049_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 110 | `Assault050_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 111 | `Assault051_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 112 | `Assault052_x264.mp4` | Assault | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 113 | `Burglary022_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 114 | `Burglary023_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 115 | `Burglary025_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 116 | `Burglary026_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 117 | `Burglary027_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 118 | `Burglary028_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 119 | `Burglary029_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 120 | `Burglary030_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 121 | `Burglary031_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 122 | `Burglary034_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 123 | `Burglary036_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 124 | `Burglary038_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 125 | `Burglary039_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 126 | `Burglary040_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 127 | `Burglary041_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 128 | `Burglary042_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 129 | `Burglary043_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 130 | `Burglary044_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 131 | `Burglary045_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 132 | `Burglary046_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 133 | `Burglary047_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 134 | `Burglary048_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 135 | `Burglary049_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 136 | `Burglary050_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 137 | `Burglary051_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 138 | `Burglary052_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 139 | `Burglary053_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 140 | `Burglary054_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 141 | `Burglary055_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 142 | `Burglary056_x264.mp4` | Burglary | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 143 | `Explosion023_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 144 | `Explosion024_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 145 | `Explosion026_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 146 | `Explosion030_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 147 | `Explosion032_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 148 | `Explosion034_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 149 | `Explosion037_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 150 | `Explosion038_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 151 | `Explosion040_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 152 | `Explosion041_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 153 | `Explosion042_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 154 | `Explosion044_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 155 | `Explosion045_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 156 | `Explosion046_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 157 | `Explosion047_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 158 | `Explosion048_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 159 | `Explosion050_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 160 | `Explosion051_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 161 | `Explosion052_x264.mp4` | Explosion | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 162 | `Fighting022_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 163 | `Fighting023_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 164 | `Fighting024_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 165 | `Fighting025_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 166 | `Fighting026_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 167 | `Fighting027_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 168 | `Fighting028_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 169 | `Fighting029_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 170 | `Fighting030_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 171 | `Fighting031_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 172 | `Fighting032_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 173 | `Fighting034_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 174 | `Fighting035_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 175 | `Fighting036_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 176 | `Fighting037_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 177 | `Fighting038_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 178 | `Fighting039_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 179 | `Fighting040_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 180 | `Fighting041_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 181 | `Fighting043_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 182 | `Fighting044_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 183 | `Fighting045_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 184 | `Fighting046_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 185 | `Fighting048_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 186 | `Fighting049_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 187 | `Fighting050_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 188 | `Fighting051_x264.mp4` | Fighting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 189 | `Normal_Videos031_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 190 | `Normal_Videos032_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 191 | `Normal_Videos035_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 192 | `Normal_Videos036_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 193 | `Normal_Videos037_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 194 | `Normal_Videos038_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 195 | `Normal_Videos039_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 196 | `Normal_Videos040_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 197 | `Normal_Videos043_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 198 | `Normal_Videos044_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 199 | `Normal_Videos045_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 200 | `Normal_Videos046_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 201 | `Normal_Videos047_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 202 | `Normal_Videos049_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 203 | `Normal_Videos052_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 204 | `Normal_Videos053_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 205 | `Normal_Videos054_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 206 | `Normal_Videos055_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 207 | `Normal_Videos057_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 208 | `Normal_Videos058_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 209 | `Normal_Videos060_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 210 | `Normal_Videos061_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 211 | `Normal_Videos062_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 212 | `Normal_Videos064_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 213 | `Normal_Videos065_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 214 | `Normal_Videos066_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 215 | `Normal_Videos068_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 216 | `Normal_Videos069_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 217 | `Normal_Videos071_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 218 | `Normal_Videos072_x264.mp4` | NormalVideos | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 219 | `RoadAccidents023_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 220 | `RoadAccidents024_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 221 | `RoadAccidents025_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 222 | `RoadAccidents026_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 223 | `RoadAccidents027_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 224 | `RoadAccidents028_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 225 | `RoadAccidents029_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 226 | `RoadAccidents030_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 227 | `RoadAccidents031_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 228 | `RoadAccidents032_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 229 | `RoadAccidents033_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 230 | `RoadAccidents034_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 231 | `RoadAccidents035_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 232 | `RoadAccidents036_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 233 | `RoadAccidents037_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 234 | `RoadAccidents038_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 235 | `RoadAccidents039_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 236 | `RoadAccidents040_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 237 | `RoadAccidents041_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 238 | `RoadAccidents042_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 239 | `RoadAccidents043_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 240 | `RoadAccidents044_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 241 | `RoadAccidents046_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 242 | `RoadAccidents047_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 243 | `RoadAccidents048_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 244 | `RoadAccidents049_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 245 | `RoadAccidents050_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 246 | `RoadAccidents051_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 247 | `RoadAccidents052_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 248 | `RoadAccidents053_x264.mp4` | RoadAccidents | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 249 | `Robbery021_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 250 | `Robbery022_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 251 | `Robbery023_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 252 | `Robbery024_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 253 | `Robbery025_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 254 | `Robbery026_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 255 | `Robbery027_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 256 | `Robbery028_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 257 | `Robbery029_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 258 | `Robbery030_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 259 | `Robbery031_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 260 | `Robbery032_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 261 | `Robbery033_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 262 | `Robbery034_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 263 | `Robbery035_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 264 | `Robbery036_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 265 | `Robbery037_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 266 | `Robbery038_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 267 | `Robbery039_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 268 | `Robbery040_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 269 | `Robbery041_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 270 | `Robbery042_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 271 | `Robbery043_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 272 | `Robbery044_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 273 | `Robbery045_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 274 | `Robbery046_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 275 | `Robbery047_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 276 | `Robbery049_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 277 | `Robbery051_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 278 | `Robbery052_x264.mp4` | Robbery | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 279 | `Shooting023_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 280 | `Shooting025_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 281 | `Shooting027_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 282 | `Shooting029_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 283 | `Shooting030_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 284 | `Shooting031_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 285 | `Shooting036_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 286 | `Shooting038_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 287 | `Shooting039_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 288 | `Shooting040_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 289 | `Shooting041_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 290 | `Shooting042_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 291 | `Shooting044_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 292 | `Shooting050_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 293 | `Shooting051_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 294 | `Shooting052_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 295 | `Shooting053_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 296 | `Shooting054_x264.mp4` | Shooting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 297 | `Shoplifting024_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 298 | `Shoplifting025_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 299 | `Shoplifting026_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 300 | `Shoplifting030_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 301 | `Shoplifting032_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 302 | `Shoplifting036_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 303 | `Shoplifting038_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 304 | `Shoplifting040_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 305 | `Shoplifting041_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 306 | `Shoplifting042_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 307 | `Shoplifting043_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 308 | `Shoplifting045_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 309 | `Shoplifting047_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 310 | `Shoplifting048_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 311 | `Shoplifting050_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 312 | `Shoplifting051_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 313 | `Shoplifting052_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 314 | `Shoplifting053_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 315 | `Shoplifting054_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 316 | `Shoplifting055_x264.mp4` | Shoplifting | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 317 | `Stealing023_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 318 | `Stealing024_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 319 | `Stealing025_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 320 | `Stealing026_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 321 | `Stealing027_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 322 | `Stealing028_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 323 | `Stealing029_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 324 | `Stealing030_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 325 | `Stealing031_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 326 | `Stealing032_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 327 | `Stealing035_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 328 | `Stealing037_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 329 | `Stealing042_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 330 | `Stealing043_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 331 | `Stealing044_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 332 | `Stealing045_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 333 | `Stealing046_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 334 | `Stealing047_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 335 | `Stealing048_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 336 | `Stealing049_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 337 | `Stealing050_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 338 | `Stealing051_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 339 | `Stealing052_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 340 | `Stealing053_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 341 | `Stealing054_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 342 | `Stealing055_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 343 | `Stealing057_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 344 | `Stealing059_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 345 | `Stealing060_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 346 | `Stealing061_x264.mp4` | Stealing | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 347 | `Vandalism021_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 348 | `Vandalism022_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 349 | `Vandalism023_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 350 | `Vandalism024_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 351 | `Vandalism025_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 352 | `Vandalism026_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 353 | `Vandalism027_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 354 | `Vandalism029_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 355 | `Vandalism030_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 356 | `Vandalism031_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 357 | `Vandalism032_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 358 | `Vandalism033_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 359 | `Vandalism034_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 360 | `Vandalism035_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 361 | `Vandalism037_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 362 | `Vandalism038_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 363 | `Vandalism039_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 364 | `Vandalism040_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 365 | `Vandalism041_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 366 | `Vandalism042_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 367 | `Vandalism043_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 368 | `Vandalism044_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 369 | `Vandalism045_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 370 | `Vandalism046_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 371 | `Vandalism047_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 372 | `Vandalism048_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 373 | `Vandalism049_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |
| 374 | `Vandalism050_x264.mp4` | Vandalism | Anomaly_Train | train | **COMPLIANT (Train Only)** |

---

## 4. Final Verdict

**Integrity Verdict: PASS**  
All split leakage issues identified in the audit of the initial preparation have been completely eradicated. The dataset in `backend/training/experiments/full14_expanded/dataset_v2/` is clean, strictly isolated, and ready for model training.
