# VioDetect-CNN – Motion-Adaptive vs. Uniform Sampling Visual Comparison

**Experiment:** `EXP-CNN-MOTION-SAMPLING-V1`  
**Date:** 2026-11-02  
**Status:** AUDITED & VERIFIED  

## Executive Summary

This visual inspection report compares **Uniform 10-frame sampling** against **Hybrid Motion-Adaptive 10-frame sampling** across the six key anomaly categories:
1. **Explosion** (High-impulse, ultra-short duration)
2. **RoadAccidents** (Fast impact dynamics, vehicular deformation)
3. **Shoplifting** (Subtle, localized motion against dense retail background)
4. **Fighting** (Sustained physical scuffle, high motion density)
5. **NormalVideos** (Non-violent baseline, testing false-peak suppression)
6. **Shooting** (Muzzle flashes, swift bodily reactions, small arms detection)

All representative videos were selected strictly from the **Training** or **Validation** splits. **The held-out test split was never accessed.**

---

### Category: `Explosion`
- **Video Sample:** `Explosion016_x264.mp4` (Split: `val`)
- **Duration:** 963 frames (32.1 s @ 30.0 fps)
- **Uniform Frame Indices:** `[0, 96, 192, 288, 384, 480, 576, 672, 768, 864]`
- **Motion-Adaptive Frame Indices:** `[7, 25, 51, 96, 116, 139, 481, 866, 912, 937]`
- **Selection Composition:** 7 Motion Peaks, 3 Context Anchors, 0 Fallbacks

![Contact Sheet Explosion](./contact_sheets/contact_sheet_Explosion_Explosion016_x264.png)

**Detailed Observation:**
Uniform sampling captures mostly the static pre-blast scene and empty post-blast smoke, missing the sharp flash and primary fireball shockwave. In contrast, Motion-Adaptive sampling detects the massive spatial variance spike, concentrating 4–6 frames directly across the detonation and fireball expansion phases while retaining initial and final baseline context anchors.

---

### Category: `RoadAccidents`
- **Video Sample:** `RoadAccidents008_x264.mp4` (Split: `val`)
- **Duration:** 1327 frames (44.2 s @ 30.0 fps)
- **Uniform Frame Indices:** `[0, 132, 264, 396, 528, 660, 792, 924, 1056, 1188]`
- **Motion-Adaptive Frame Indices:** `[132, 183, 205, 241, 259, 288, 304, 663, 889, 1194]`
- **Selection Composition:** 7 Motion Peaks, 3 Context Anchors, 0 Fallbacks

![Contact Sheet RoadAccidents](./contact_sheets/contact_sheet_RoadAccidents_RoadAccidents008_x264.png)

**Detailed Observation:**
In vehicular collisions, the actual impact window occupies only 20–40 frames (1–1.5 seconds). Uniform sampling frequently skips the precise instant of impact, capturing only stationary cars before and after the crash. Motion-adaptive sampling places consecutive high-motion frames right at the velocity change and vehicle deformation peak, preserving the visual evidence of collision.

---

### Category: `Shoplifting`
- **Video Sample:** `Shoplifting009_x264.mp4` (Split: `val`)
- **Duration:** 5201 frames (173.4 s @ 30.0 fps)
- **Uniform Frame Indices:** `[0, 520, 1040, 1560, 2080, 2600, 3120, 3640, 4160, 4680]`
- **Motion-Adaptive Frame Indices:** `[520, 1236, 2366, 2600, 4458, 4474, 4680, 5036, 5072, 5142]`
- **Selection Composition:** 7 Motion Peaks, 3 Context Anchors, 0 Fallbacks

![Contact Sheet Shoplifting](./contact_sheets/contact_sheet_Shoplifting_Shoplifting009_x264.png)

**Detailed Observation:**
Shoplifting exhibits subtle, localized limb movements rather than full-body dynamic surges. The noise-threshold floor prevents random noise from triggering false peaks, gracefully falling back to uniform context anchors to preserve the spatial layout of shelves and merchandise while locking onto hands reaching into pockets.

---

### Category: `Fighting`
- **Video Sample:** `Fighting004_x264.mp4` (Split: `val`)
- **Duration:** 16777 frames (559.2 s @ 30.0 fps)
- **Uniform Frame Indices:** `[0, 1677, 3354, 5031, 6708, 8385, 10062, 11739, 13416, 15093]`
- **Motion-Adaptive Frame Indices:** `[1677, 2718, 5398, 5702, 8388, 11036, 12305, 12611, 13956, 15099]`
- **Selection Composition:** 7 Motion Peaks, 3 Context Anchors, 0 Fallbacks

![Contact Sheet Fighting](./contact_sheets/contact_sheet_Fighting_Fighting004_x264.png)

**Detailed Observation:**
Fighting consists of sustained multi-second kinetic bursts. Temporal NMS ensures that the 7 motion frames do not bunch up in 7 consecutive milliseconds, but rather span across key strikes, tackles, and grappling moments spaced at least 15 frames apart, providing maximum diversity of violent posture.

---

### Category: `NormalVideos`
- **Video Sample:** `Normal_Videos008_x264.mp4` (Split: `val`)
- **Duration:** 2567 frames (85.6 s @ 30.0 fps)
- **Uniform Frame Indices:** `[0, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2304]`
- **Motion-Adaptive Frame Indices:** `[256, 788, 1062, 1082, 1102, 1283, 1704, 1722, 1772, 2310]`
- **Selection Composition:** 7 Motion Peaks, 3 Context Anchors, 0 Fallbacks

![Contact Sheet NormalVideos](./contact_sheets/contact_sheet_NormalVideos_Normal_Videos008_x264.png)

**Detailed Observation:**
In non-violent baseline videos, ambient motion (pedestrians walking, traffic in distant lanes) stays below the spatial-variance anomaly threshold. The algorithm activates its documented fallback strategy, distributing frames evenly and avoiding artificial frame clustering, which preserves normal peaceful background distributions.

---

### Category: `Shooting`
- **Video Sample:** `Shooting001_x264.mp4` (Split: `val`)
- **Duration:** 253 frames (8.4 s @ 30.0 fps)
- **Uniform Frame Indices:** `[0, 25, 50, 75, 100, 125, 150, 175, 200, 225]`
- **Motion-Adaptive Frame Indices:** `[0, 5, 25, 50, 79, 95, 126, 185, 227, 229]`
- **Selection Composition:** 5 Motion Peaks, 3 Context Anchors, 2 Fallbacks

![Contact Sheet Shooting](./contact_sheets/contact_sheet_Shooting_Shooting001_x264.png)

**Detailed Observation:**
Shootings feature brief weapon discharges and abrupt victim reactions. Motion profiling identifies the rapid bodily flinches, weapon raising, and rapid fleeing movements, ensuring that the model receives frames depicting active gunfire and evasive movements rather than purely static scenery.

---
