"""
candidate_aggregator.py
=======================
Isolated Candidate Implementation of Top-K Frame Probability Aggregation
for VioDetect-CNN Video Inference.

STRICT CONSTRAINTS:
- Completely isolated from production services (backend/services/prediction_service.py).
- Zero new external dependencies (uses standard numpy and python standard library).
- Preserves the canonical 14-class alphabetical mapping.
- Accepts the standard (N, 14) frame probability matrix produced by Full14_v1.
- Implements exact Top-K per-class probability aggregation with NormalVideos override.

MATHEMATICAL SPECIFICATION:
Given a matrix of frame predictions P of shape (N, 14), where P[t, c] is the softmax
probability of class c on frame t:
1. For each class column c in 0..13:
   Sort descending: P_(1),c >= P_(2),c >= ... >= P_(N),c
2. Top-K Mean:
   P_tilde_c = (1 / K) * sum_{i=1..K} P_(i),c   (where K = min(k, N))
3. Distribution Normalization:
   P_agg_c = P_tilde_c / sum_{j=0..13} P_tilde_j
4. Raw Class Winner:
   raw_idx = argmax_{c} P_agg_c
5. Threshold Refinement (NormalVideos Override):
   normal_idx = CLASS_NAMES.index('NormalVideos')
   if raw_idx != normal_idx and P_agg[normal_idx] > override_threshold:
       final_idx = normal_idx
       confidence = P_agg[normal_idx]
       override_applied = True
   else:
       final_idx = raw_idx
       confidence = P_agg[raw_idx]
       override_applied = False
"""

from typing import Dict, Any, Union, List
import numpy as np

# Canonical 14 classes in exact alphabetical order matching production
CLASS_NAMES: List[str] = [
    'Abuse', 'Arrest', 'Arson', 'Assault', 'Burglary', 'Explosion',
    'Fighting', 'NormalVideos', 'RoadAccidents', 'Robbery', 'Shooting',
    'Shoplifting', 'Stealing', 'Vandalism'
]

NORMAL_CLASS_NAME: str = 'NormalVideos'
NORMAL_CLASS_INDEX: int = CLASS_NAMES.index(NORMAL_CLASS_NAME)
DEFAULT_OVERRIDE_THRESHOLD: float = 0.35
DEFAULT_TOP_K: int = 3

class TopKAggregator:
    """
    Isolated aggregator implementing Top-K probability pooling over video frames.
    """
    def __init__(self, k: int = DEFAULT_TOP_K, normal_override_threshold: float = DEFAULT_OVERRIDE_THRESHOLD):
        if k < 1:
            raise ValueError(f"k must be >= 1, received {k}")
        if not (0.0 <= normal_override_threshold <= 1.0):
            raise ValueError(f"normal_override_threshold must be in [0, 1], received {normal_override_threshold}")
        self.k = k
        self.normal_override_threshold = normal_override_threshold

    def aggregate(self, frame_predictions: Union[np.ndarray, List[List[float]]]) -> Dict[str, Any]:
        """
        Aggregates frame-level 14-class probability distributions into a video-level decision.

        Args:
            frame_predictions: Array-like of shape (N, 14), where N >= 1 frames.

        Returns:
            Dict containing video-level prediction, category, confidence, and debug telemetry.
        """
        arr = np.asarray(frame_predictions, dtype=np.float64)

        if arr.ndim != 2:
            raise ValueError(f"Expected 2D array of shape (N, 14), received shape {arr.shape}")
        if arr.shape[1] != len(CLASS_NAMES):
            raise ValueError(f"Expected 14 class columns, received {arr.shape[1]}")
        if arr.shape[0] == 0:
            raise ValueError("Empty frame predictions array provided.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Input predictions contain non-finite values (NaN or Inf).")

        num_frames = arr.shape[0]
        eff_k = min(self.k, num_frames)

        # 1. Sort probabilities per class descending
        sorted_probs = np.sort(arr, axis=0)[::-1] # Shape: (N, 14)

        # 2. Average the top-K frames per class
        top_k_means = np.mean(sorted_probs[:eff_k, :], axis=0) # Shape: (14,)

        # 3. Normalize to valid probability distribution
        total_sum = np.sum(top_k_means)
        if total_sum <= 0:
            # Fallback to uniform distribution if all zeros
            norm_probs = np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))
        else:
            norm_probs = top_k_means / total_sum

        # 4. Determine raw winner
        raw_winner_idx = int(np.argmax(norm_probs))
        raw_winner_label = CLASS_NAMES[raw_winner_idx]
        raw_winner_conf = float(norm_probs[raw_winner_idx])

        # 5. Apply NormalVideos threshold override
        normal_score = float(norm_probs[NORMAL_CLASS_INDEX])
        override_applied = False

        if raw_winner_idx != NORMAL_CLASS_INDEX and normal_score > self.normal_override_threshold:
            final_idx = NORMAL_CLASS_INDEX
            final_label = NORMAL_CLASS_NAME
            final_conf = normal_score
            override_applied = True
        else:
            final_idx = raw_winner_idx
            final_label = raw_winner_label
            final_conf = raw_winner_conf

        primary_prediction = "Non-Violent" if final_label == NORMAL_CLASS_NAME else "Violent"

        return {
            "Primary Prediction": primary_prediction,
            "Detected Category": final_label,
            "Confidence Score": round(final_conf, 2),
            "Raw Category": raw_winner_label,
            "Raw Confidence": round(raw_winner_conf, 2),
            "NormalVideos Score": round(normal_score, 4),
            "Override Applied": override_applied,
            "Top_K_Used": eff_k,
            "Total Frames": num_frames,
            "Aggregated Probabilities": {
                CLASS_NAMES[i]: round(float(norm_probs[i]), 4) for i in range(len(CLASS_NAMES))
            }
        }
