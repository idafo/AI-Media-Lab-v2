import unittest
import numpy as np

from engine.media.tracking import make_grid_queries, summarize_tracks


class TrackingCoreTests(unittest.TestCase):
    def test_grid_is_resolution_agnostic_and_inside_frame(self):
        points = make_grid_queries(1920, 1080, grid_size=12)
        self.assertEqual(points.shape, (144, 3))
        self.assertTrue(np.all(points[:, 0] == 0))
        self.assertTrue(np.all(points[:, 1] >= 0))
        self.assertTrue(np.all(points[:, 1] < 1920))
        self.assertTrue(np.all(points[:, 2] >= 0))
        self.assertTrue(np.all(points[:, 2] < 1080))

    def test_stable_tracks_pass_quality_gate(self):
        t = np.arange(8, dtype=np.float32)
        tracks = np.zeros((8, 4, 2), dtype=np.float32)
        tracks[:, :, 0] = t[:, None] * 2
        visibility = np.ones((8, 4), dtype=np.float32)
        result = summarize_tracks(tracks, visibility)
        self.assertTrue(result.valid)
        self.assertAlmostEqual(result.visible_ratio, 1.0)
        self.assertAlmostEqual(result.surviving_points_ratio, 1.0)

    def test_lost_tracks_lower_visibility(self):
        tracks = np.zeros((8, 4, 2), dtype=np.float32)
        visibility = np.zeros((8, 4), dtype=np.float32)
        visibility[:4, :2] = 1
        result = summarize_tracks(tracks, visibility)
        self.assertFalse(result.valid)
        self.assertLess(result.visible_ratio, 0.55)

    def test_query_validation(self):
        from engine.media.tracking import make_query_tensor
        q = make_query_tensor(np.array([[0, 10, 20]], dtype=np.float32))
        self.assertEqual(q.shape, (1, 3))
        with self.assertRaises(ValueError):
            make_query_tensor(np.zeros((2, 2), dtype=np.float32))

    def test_replenishment_avoids_existing_points(self):
        from engine.media.tracking import select_replenishment_queries
        existing = np.array([[100, 100], [200, 200]], dtype=np.float32)
        q = select_replenishment_queries(1920, 1080, existing, 20,
                                         grid_size=12, min_distance=18)
        self.assertLessEqual(len(q), 20)
        self.assertTrue(np.all(q[:, 0] == 0))
        for point in q[:, 1:3]:
            self.assertTrue(np.all(np.linalg.norm(existing - point, axis=1) >= 18))

    def test_track_lifetime_stitches_overlapping_windows(self):
        from engine.media.tracking import summarize_track_lifetimes
        times = np.arange(6, dtype=np.float32) * 0.5
        windows = [
            {"start_frame": 0, "end_frame": 4,
             "track_ids": np.array([7]),
             "visibility": np.ones((4, 1), dtype=bool)},
            {"start_frame": 2, "end_frame": 6,
             "track_ids": np.array([7]),
             "visibility": np.ones((4, 1), dtype=bool)},
        ]
        result = summarize_track_lifetimes(windows, times)
        self.assertEqual(result["unique_track_ids"], 1)
        self.assertAlmostEqual(result["median_lifetime_sec"], 2.5)

    def test_invalid_shapes_rejected(self):
        with self.assertRaises(ValueError):
            make_grid_queries(10, 10)
        with self.assertRaises(ValueError):
            summarize_tracks(np.zeros((3, 2)), np.zeros((3, 2)))


if __name__ == "__main__":
    unittest.main()
