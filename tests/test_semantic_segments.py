import unittest
import numpy as np

from engine.media.semantic_segments import group_semantic_segments


class SemanticSegmentTests(unittest.TestCase):
    def test_groups_consecutive_winning_categories(self):
        times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5]
        categories = ["train", "monster"]
        scores = np.array([
            [0.8, 0.2], [0.7, 0.3], [0.75, 0.25],
            [0.2, 0.8], [0.3, 0.7], [0.25, 0.75],
        ])
        result = group_semantic_segments(times, categories, scores, radius=0,
                                         min_frames=2, bridge_gaps=0)
        self.assertEqual([x.label for x in result], ["train", "monster"])
        self.assertEqual([x.frame_count for x in result], [3, 3])

    def test_smoothing_suppresses_single_frame_spike(self):
        times = [0.0, 1.0, 2.0, 3.0, 4.0]
        categories = ["environment", "train"]
        scores = np.array([
            [0.8, 0.2], [0.8, 0.2], [0.1, 0.9],
            [0.8, 0.2], [0.8, 0.2],
        ])
        result = group_semantic_segments(times, categories, scores, radius=1,
                                         min_frames=2, bridge_gaps=0)
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].label, "environment")

    def test_short_segments_are_preserved_and_flagged(self):
        times = [0.0, 0.5, 1.0, 1.5]
        categories = ["environment", "impact"]
        scores = np.array([
            [0.9, 0.1],
            [0.1, 0.9],
            [0.9, 0.1],
            [0.9, 0.1],
        ])
        result = group_semantic_segments(
            times, categories, scores, radius=0, min_frames=2, bridge_gaps=0
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0].label, "environment")
        self.assertEqual(result[0].frame_count, 1)
        self.assertTrue(result[0].is_short)
        self.assertEqual(result[1].frame_count, 3)
        self.assertFalse(result[1].is_short)

    def test_rejects_non_monotonic_times_and_bad_shape(self):
        with self.assertRaises(ValueError):
            group_semantic_segments([0, 1, 1], ["a"], np.ones((3, 1)))
        with self.assertRaises(ValueError):
            group_semantic_segments([0, 1], ["a", "b"], np.ones((2, 1)))


if __name__ == "__main__":
    unittest.main()
