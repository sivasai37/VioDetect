"""
motion_analyzer.py
==================
Isolated experimental module for temporal-motion feature analysis.
Designed for offline evaluation in VioDetect-CNN.

STRICT CONSTRAINTS:
- Does NOT alter production code, model weights, or APIs.
- Downsamples frames to 320 x 240 for efficient calculation.
- Computes frame-to-frame delta, spatial variation, and temporal burstiness.
- Does NOT automatically label high motion as violence.
"""

from typing import Dict, Any, List
import cv2
import numpy as np

class TemporalMotionAnalyzer:
    def __init__(self, target_width: int = 320, target_height: int = 240, diff_threshold: int = 25):
        self.target_size = (target_width, target_height)
        self.diff_threshold = diff_threshold

    def analyze_video(self, video_path: str, max_pairs: int = 120) -> Dict[str, Any]:
        """
        Analyzes consecutive frame-to-frame motion dynamics across the video.
        
        Args:
            video_path: Absolute or relative path to the video file.
            max_pairs: Maximum consecutive frame pairs to sample across the video.
            
        Returns:
            Dictionary containing descriptive motion statistics.
        """
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Unable to open video: {video_path}")

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        
        if total_frames < 2:
            cap.release()
            raise ValueError("Video contains fewer than 2 frames.")

        # Determine sampling step to sample up to max_pairs consecutive pairs evenly across duration
        step = max(1, total_frames // max_pairs)
        
        frame_energies: List[float] = []
        active_area_fractions: List[float] = []
        spatial_block_variances: List[float] = []
        spatial_peak_to_means: List[float] = []

        prev_gray = None

        # Sample consecutive pairs: for sampled indices i, read frame i and i+1
        sample_indices = range(0, total_frames - 1, step)
        
        for idx in sample_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret1, frame1 = cap.read()
            ret2, frame2 = cap.read()
            if not ret1 or not ret2:
                break

            # 1. Downsample to 320 x 240
            f1_resized = cv2.resize(frame1, self.target_size)
            f2_resized = cv2.resize(frame2, self.target_size)

            # 2. Grayscale conversion + 5x5 Gaussian blur for noise suppression
            g1 = cv2.GaussianBlur(cv2.cvtColor(f1_resized, cv2.COLOR_BGR2GRAY), (5, 5), 0)
            g2 = cv2.GaussianBlur(cv2.cvtColor(f2_resized, cv2.COLOR_BGR2GRAY), (5, 5), 0)

            # 3. Frame-to-frame absolute difference
            diff = cv2.absdiff(g1, g2)
            energy = float(np.mean(diff))
            frame_energies.append(energy)

            # 4. Active motion area fraction (percentage of pixels exceeding noise threshold)
            _, thresh = cv2.threshold(diff, self.diff_threshold, 255, cv2.THRESH_BINARY)
            active_fraction = float(np.count_nonzero(thresh)) / (self.target_size[0] * self.target_size[1])
            active_area_fractions.append(active_fraction)

            # 5. Spatial variation (Grid Block Analysis: 4 x 4 = 16 spatial blocks)
            # Differentiates localized movement (few blocks moving) from global camera panning (all blocks moving equally)
            h, w = self.target_size[1], self.target_size[0]
            bh, bw = h // 4, w // 4
            block_means = []
            for r in range(4):
                for c in range(4):
                    block = diff[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw]
                    block_means.append(float(np.mean(block)))

            block_std = float(np.std(block_means))
            spatial_block_variances.append(block_std)

            peak_block = float(np.max(block_means))
            mean_block = float(np.mean(block_means)) + 1e-5
            spatial_peak_to_means.append(peak_block / mean_block)

        cap.release()

        if not frame_energies:
            raise ValueError(f"Could not extract any valid motion pairs from {video_path}")

        energies_arr = np.array(frame_energies)
        active_arr = np.array(active_area_fractions)
        spatial_std_arr = np.array(spatial_block_variances)
        peak_ratio_arr = np.array(spatial_peak_to_means)

        # Statistical measures
        mean_energy = float(np.mean(energies_arr))
        peak_energy = float(np.max(energies_arr))
        # Temporal burstiness / jerkiness: variance of energy across time
        temporal_energy_var = float(np.var(energies_arr))
        temporal_energy_std = float(np.std(energies_arr))
        
        # Spatial distribution metrics
        mean_active_area_pct = float(np.mean(active_arr)) * 100.0
        peak_active_area_pct = float(np.max(active_arr)) * 100.0
        mean_spatial_std = float(np.mean(spatial_std_arr))
        mean_peak_to_mean_ratio = float(np.mean(peak_ratio_arr))

        # Interpretation of camera vs. subject movement:
        # High active area (>60%) with low peak-to-mean ratio (<1.8) suggests global camera shake / pan
        # Moderate active area (10-45%) with high peak-to-mean ratio (>2.2) suggests localized subject interaction
        motion_localization = "Localized Activity" if mean_peak_to_mean_ratio > 2.0 else "Distributed / Global Motion"

        return {
            "total_frames": total_frames,
            "duration_sec": round(total_frames / fps, 2),
            "sampled_pairs": len(frame_energies),
            "mean_motion_energy": round(mean_energy, 2),
            "peak_motion_energy": round(peak_energy, 2),
            "temporal_burstiness_std": round(temporal_energy_std, 2),
            "temporal_burstiness_var": round(temporal_energy_var, 2),
            "mean_active_area_pct": round(mean_active_area_pct, 2),
            "peak_active_area_pct": round(peak_active_area_pct, 2),
            "mean_spatial_block_std": round(mean_spatial_std, 2),
            "spatial_peak_to_mean_ratio": round(mean_peak_to_mean_ratio, 2),
            "motion_pattern": motion_localization
        }
