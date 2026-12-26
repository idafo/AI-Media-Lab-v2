import unittest
import numpy as np

from engine.media.tracking_sampling import (
    adaptive_feature_queries, recover_queries_at_window_start,
)


class AdaptiveSamplingTests(unittest.TestCase):
    def test_feature_queries_are_valid_and_inside_fhd_frame(self):
        image = np.zeros((1080, 1920, 3), np.uint8)
        image[200:800:24, 200:1700:24] = 255
        queries = adaptive_feature_queries(image, 120, grid_size=20)
        self.assertGreater(len(queries), 60)
        self.assertEqual(queries.shape[1], 3)
        self.assertTrue(np.all(queries[:, 0] == 0))
        self.assertTrue(np.all(queries[:, 1] >= 0))
        self.assertTrue(np.all(queries[:, 1] < 1920))
        self.assertTrue(np.all(queries[:, 2] >= 0))
        self.assertTrue(np.all(queries[:, 2] < 1080))

    def test_replenishment_avoids_existing_tracks(self):
        image = np.random.default_rng(4).integers(0, 256, (360, 640, 3), dtype=np.uint8)
        existing = np.array([[320, 180], [100, 100]], np.float32)
        queries = adaptive_feature_queries(image, 40, existing, grid_size=12)
        for point in queries[:, 1:3]:
            self.assertGreaterEqual(np.min(np.linalg.norm(existing - point, axis=1)), 1.0)

    def test_occluded_track_is_extrapolated_for_short_gap(self):
        tracks = np.zeros((6, 2, 2), np.float32)
        tracks[:, 0, 0] = np.arange(6) * 3
        tracks[:, 1, 0] = np.arange(6) * 5
        visibility = np.ones((6, 2), bool)
        visibility[4, 0] = False
        visibility[2:5, 1] = False
        xy, ids = recover_queries_at_window_start(
            tracks, visibility, 4, 100, 100, max_occlusion_gap=2
        )
        self.assertEqual(ids.tolist(), [0])
        self.assertAlmostEqual(float(xy[0, 0]), 12.0, places=4)

    def test_track_is_recovered_across_full_window_overlap(self):
        tracks = np.zeros((12, 1, 2), np.float32)
        tracks[:, 0, 0] = np.arange(12) * 2.0
        visibility = np.zeros((12, 1), bool)
        visibility[:8, 0] = True
        # The next window begins at local frame 11: three sampled frames
        # after the last visible observation. An overlap of four must retain it.
        xy, ids = recover_queries_at_window_start(
            tracks, visibility, 11, 100, 100, max_occlusion_gap=4
        )
        self.assertEqual(ids.tolist(), [0])
        self.assertAlmostEqual(float(xy[0, 0]), 22.0, places=4)

    def test_gap_larger_than_window_overlap_is_rejected(self):
        tracks = np.zeros((12, 1, 2), np.float32)
        visibility = np.zeros((12, 1), bool)
        visibility[0, 0] = True
        xy, ids = recover_queries_at_window_start(
            tracks, visibility, 6, 100, 100, max_occlusion_gap=4
        )
        self.assertEqual(ids.tolist(), [])
        self.assertEqual(xy.shape, (0, 2))

    def test_carry_selection_caps_and_spreads_tracks(self):
        from engine.media.tracking_sampling import select_stable_carry_points
        tracks = np.zeros((8, 4, 2), np.float32)
        visibility = np.ones((8, 4), bool)
        xy = np.array([[10, 10], [12, 12], [80, 80], [150, 150]], np.float32)
        selected = select_stable_carry_points(
            tracks, visibility, 7, np.arange(4), xy,
            max_points=2, min_distance=20,
        )
        self.assertEqual(len(selected), 2)
        self.assertNotEqual(int(selected[0]), int(selected[1]))

    def test_long_lost_and_out_of_frame_tracks_are_dropped(self):
        tracks = np.zeros((6, 2, 2), np.float32)
        tracks[:, 0, 0] = np.arange(6) * 4
        tracks[:, 1, 0] = 200
        visibility = np.zeros((6, 2), bool)
        visibility[0, 0] = True
        visibility[4, 1] = True
        xy, ids = recover_queries_at_window_start(
            tracks, visibility, 5, 100, 100, max_occlusion_gap=2
        )
        self.assertEqual(ids.tolist(), [])
        self.assertEqual(xy.shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
