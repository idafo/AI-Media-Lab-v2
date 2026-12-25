import unittest
import numpy as np
from engine.media.scenes import analyze_sampled_frames


class SceneAnalysisTests(unittest.TestCase):
    def test_detects_hard_cut_between_distinct_scenes(self):
        frames = np.zeros((8, 24, 32, 3), dtype=np.uint8)
        frames[4:] = 255
        result = analyze_sampled_frames(frames, 2.0, cut_threshold=0.25)
        self.assertEqual(len(result.cut_times), 1)
        self.assertAlmostEqual(result.cut_times[0], 2.0)

    def test_static_scene_has_no_cut(self):
        frames = np.full((10, 24, 32, 3), 80, dtype=np.uint8)
        result = analyze_sampled_frames(frames, 2.0)
        self.assertEqual(result.cut_times, ())
        self.assertTrue(all(value == 0 for value in result.motion_scores))

    def test_motion_score_does_not_saturate_at_low_change(self):
        frames = np.zeros((3, 16, 16, 3), dtype=np.uint8)
        frames[1:] = 32
        result = analyze_sampled_frames(frames, 2.0)
        self.assertAlmostEqual(result.motion_scores[0], 32 / 255, places=5)
        self.assertLess(result.motion_scores[0], 0.2)

    def test_rejects_bad_frame_shapes_and_parameters(self):
        with self.assertRaises(ValueError):
            analyze_sampled_frames(np.zeros((1, 16, 16, 3)), 2.0)
        with self.assertRaises(ValueError):
            analyze_sampled_frames(np.zeros((2, 16, 16, 3)), 0)


if __name__ == "__main__":
    unittest.main()
