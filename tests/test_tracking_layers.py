import unittest
import numpy as np

from engine.media.tracking_layers import analyze_motion_layers


class TrackingLayerTests(unittest.TestCase):
    def test_separates_independent_motion_from_dominant_affine_motion(self):
        frames, points = 6, 24
        gx, gy = np.meshgrid(np.linspace(80, 900, 6), np.linspace(60, 500, 4))
        base = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float32)
        tracks = np.empty((frames, points, 2), dtype=np.float32)
        for t in range(frames):
            tracks[t] = base + np.array([2.0 * t, 1.0 * t], dtype=np.float32)
            tracks[t, 0] += np.array([14.0 * t, -9.0 * t], dtype=np.float32)
        visibility = np.ones((frames, points), dtype=bool)

        result = analyze_motion_layers(
            tracks, visibility, ransac_threshold_px=5.0, min_correspondences=8
        )
        self.assertGreater(result["mean_global_inlier_ratio"], 0.7)
        moving = next(x for x in result["tracks"] if x["track_id"] == 0)
        stable = next(x for x in result["tracks"] if x["track_id"] == 10)
        self.assertEqual(moving["motion_class"], "independent_local_motion")
        self.assertEqual(stable["motion_class"], "global_motion_or_uncertain")

    def test_rejects_invalid_shapes(self):
        with self.assertRaises(ValueError):
            analyze_motion_layers(np.zeros((3, 4, 2)), np.zeros((3, 3)))


if __name__ == "__main__":
    unittest.main()
