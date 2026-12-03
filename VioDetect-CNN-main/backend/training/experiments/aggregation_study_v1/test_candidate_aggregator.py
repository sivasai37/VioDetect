"""
test_candidate_aggregator.py
============================
Unit test suite for TopKAggregator in candidate_aggregator.py.

Covers:
1. Standard 30-frame Top-3 aggregation.
2. Probability normalization (sums to 1.0).
3. NormalVideos 0.35 override activation vs non-activation.
4. Edge cases: N < K (1 frame, 2 frames).
5. Exact ties handling and determinism.
6. Degenerate inputs (all zeros, uniform).
7. Error handling on invalid dimensions, shapes, empty inputs, NaNs.
"""

import sys
import unittest
from pathlib import Path
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from candidate_aggregator import TopKAggregator, CLASS_NAMES, NORMAL_CLASS_INDEX

class TestTopKAggregator(unittest.TestCase):
    def setUp(self):
        self.aggregator = TopKAggregator(k=3, normal_override_threshold=0.35)

    def test_standard_30_frames_shape_and_keys(self):
        # 30 frames, uniform distribution with a clear spike in Fighting
        np.random.seed(42)
        frames = np.full((30, 14), 0.05)
        fight_idx = CLASS_NAMES.index("Fighting")
        # Give 3 frames a high Fighting spike
        frames[5, fight_idx] = 0.80
        frames[6, fight_idx] = 0.85
        frames[7, fight_idx] = 0.90

        result = self.aggregator.aggregate(frames)
        self.assertEqual(result["Primary Prediction"], "Violent")
        self.assertEqual(result["Detected Category"], "Fighting")
        self.assertEqual(result["Raw Category"], "Fighting")
        self.assertFalse(result["Override Applied"])
        self.assertEqual(result["Top_K_Used"], 3)
        self.assertEqual(result["Total Frames"], 30)

        probs = result["Aggregated Probabilities"]
        self.assertEqual(len(probs), 14)
        prob_sum = sum(probs.values())
        self.assertAlmostEqual(prob_sum, 1.0, places=3)

    def test_top_k_averaging_math_exact(self):
        # 4 frames, 14 classes
        frames = np.zeros((4, 14))
        abuse_idx = CLASS_NAMES.index("Abuse")
        # Values for Abuse across 4 frames: [0.10, 0.40, 0.20, 0.30] -> Top 3: 0.40, 0.30, 0.20 -> Mean = 0.30
        frames[0, abuse_idx] = 0.10
        frames[1, abuse_idx] = 0.40
        frames[2, abuse_idx] = 0.20
        frames[3, abuse_idx] = 0.30

        # NormalVideos gets constant 0.10 -> Top 3 mean = 0.10
        normal_idx = CLASS_NAMES.index("NormalVideos")
        frames[:, normal_idx] = 0.10

        result = self.aggregator.aggregate(frames)
        # Abuse mean = 0.30, Normal mean = 0.10, total = 0.40
        # Normalized: Abuse = 0.30 / 0.40 = 0.75, Normal = 0.10 / 0.40 = 0.25
        self.assertAlmostEqual(result["Aggregated Probabilities"]["Abuse"], 0.75, places=4)
        self.assertAlmostEqual(result["Aggregated Probabilities"]["NormalVideos"], 0.25, places=4)
        self.assertEqual(result["Detected Category"], "Abuse")

    def test_normal_override_triggers_when_exceeding_threshold(self):
        # Raw winner is Assault, but NormalVideos normalized probability is 0.38 (> 0.35)
        frames = np.zeros((30, 14))
        assault_idx = CLASS_NAMES.index("Assault")
        normal_idx = CLASS_NAMES.index("NormalVideos")

        # Top 3 Assault: 0.50 -> Mean = 0.50
        frames[:3, assault_idx] = 0.50
        # Top 3 NormalVideos: 0.38 -> Mean = 0.38
        frames[:3, normal_idx] = 0.38
        # Other classes get small values: total sum = 0.50 + 0.38 + 0.12 = 1.00
        frames[:3, 0] = 0.12

        result = self.aggregator.aggregate(frames)
        self.assertEqual(result["Raw Category"], "Assault")
        self.assertTrue(result["Override Applied"])
        self.assertEqual(result["Detected Category"], "NormalVideos")
        self.assertEqual(result["Primary Prediction"], "Non-Violent")
        self.assertAlmostEqual(result["Confidence Score"], 0.38, places=2)

    def test_normal_override_does_not_trigger_when_below_threshold(self):
        # Raw winner is Assault, NormalVideos normalized probability is 0.32 (<= 0.35)
        frames = np.zeros((30, 14))
        assault_idx = CLASS_NAMES.index("Assault")
        normal_idx = CLASS_NAMES.index("NormalVideos")

        frames[:3, assault_idx] = 0.55
        frames[:3, normal_idx] = 0.32
        frames[:3, 0] = 0.13

        result = self.aggregator.aggregate(frames)
        self.assertEqual(result["Raw Category"], "Assault")
        self.assertFalse(result["Override Applied"])
        self.assertEqual(result["Detected Category"], "Assault")
        self.assertEqual(result["Primary Prediction"], "Violent")

    def test_fewer_frames_than_k(self):
        # Only 2 frames provided (k=3) -> eff_k should be 2
        frames = np.zeros((2, 14))
        robbery_idx = CLASS_NAMES.index("Robbery")
        frames[0, robbery_idx] = 0.60
        frames[1, robbery_idx] = 0.80

        result = self.aggregator.aggregate(frames)
        self.assertEqual(result["Top_K_Used"], 2)
        self.assertEqual(result["Total Frames"], 2)
        self.assertEqual(result["Detected Category"], "Robbery")

    def test_single_frame_input(self):
        # 1 frame (k=3) -> eff_k should be 1
        frames = np.zeros((1, 14))
        arson_idx = CLASS_NAMES.index("Arson")
        frames[0, arson_idx] = 0.95

        result = self.aggregator.aggregate(frames)
        self.assertEqual(result["Top_K_Used"], 1)
        self.assertEqual(result["Detected Category"], "Arson")

    def test_exact_tie_handling_deterministic(self):
        # Abuse (index 0) and Arrest (index 1) tied at 0.50
        frames = np.zeros((10, 14))
        frames[:, 0] = 0.50
        frames[:, 1] = 0.50

        result = self.aggregator.aggregate(frames)
        # np.argmax picks first index in case of exact tie -> Abuse
        self.assertEqual(result["Detected Category"], "Abuse")

    def test_all_zeros_fallback(self):
        # All zeros frame array
        frames = np.zeros((10, 14))
        result = self.aggregator.aggregate(frames)
        # Falls back to uniform distribution 1/14
        expected_uniform = round(1.0 / 14, 4)
        for c in CLASS_NAMES:
            self.assertAlmostEqual(result["Aggregated Probabilities"][c], expected_uniform, places=4)

    def test_invalid_inputs_raise_errors(self):
        # 1D array
        with self.assertRaises(ValueError):
            self.aggregator.aggregate(np.ones(14))

        # Wrong class count (13 instead of 14)
        with self.assertRaises(ValueError):
            self.aggregator.aggregate(np.ones((10, 13)))

        # Empty array
        with self.assertRaises(ValueError):
            self.aggregator.aggregate(np.zeros((0, 14)))

        # Contains NaNs
        nan_arr = np.ones((5, 14))
        nan_arr[2, 3] = np.nan
        with self.assertRaises(ValueError):
            self.aggregator.aggregate(nan_arr)

        # Contains Infs
        inf_arr = np.ones((5, 14))
        inf_arr[2, 3] = np.inf
        with self.assertRaises(ValueError):
            self.aggregator.aggregate(inf_arr)

if __name__ == "__main__":
    unittest.main()
