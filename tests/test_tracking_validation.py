import unittest
import numpy as np

from engine.media.tracking_validation import (
    transition_metrics, is_hard_cut, forward_backward_consistency,
)


class TrackingValidationTests(unittest.TestCase):
    def test_identical_frames_are_not_cut(self):
        frame = np.zeros((120, 200, 3), np.uint8)
        frame[20:100, 40:160] = (120, 60, 180)
        metrics = transition_metrics(frame, frame.copy())
        self.assertFalse(is_hard_cut(metrics))

    def test_hard_cut_with_large_structure_change_is_detected(self):
        a = np.zeros((120, 200, 3), np.uint8)
        a[:, :100] = (240, 20, 20)
        b = np.zeros((120, 200, 3), np.uint8)
        b[:, 100:] = (20, 240, 20)
        metrics = transition_metrics(a, b)
        self.assertTrue(is_hard_cut(metrics))

    def test_forward_backward_rejects_inconsistent_track(self):
        f = np.zeros((5, 2, 2), np.float32)
        b = f.copy()
        f[:, 1, 0] = np.arange(5) * 2
        b[:, 1, 0] = np.arange(5) * 2 + 30
        vis = np.ones((5, 2), bool)
        result = forward_backward_consistency(f, vis, b, vis, threshold_px=12)
        self.assertEqual(result["per_point_median_error_px"], [0.0, 30.0])
        self.assertEqual(result["passed_points"], 1)
        self.assertAlmostEqual(result["pass_ratio"], 0.5)

    def test_point_specific_visibility_and_nonfinite_errors(self):
        f = np.zeros((5, 3, 2), np.float32)
        b = f.copy()
        b[:, :, 0] = [[0, 80, 1], [4, 12, 1], [8, 10, np.nan],
                      [90, 14, 1], [90, 80, 1]]
        fv = np.ones((5, 3), bool)
        bv = fv.copy()
        fv[3:, 0] = False
        bv[[0, 4], 1] = False
        bv[3:, 2] = False
        result = forward_backward_consistency(f, fv, b, bv, threshold_px=12)
        self.assertEqual(result["per_point_median_error_px"], [4.0, 12.0, None])
        self.assertEqual(result["passed_points"], 2)

    def test_forward_backward_requires_joint_visibility(self):
        f = np.zeros((5, 1, 2), np.float32)
        vis = np.zeros((5, 1), bool)
        result = forward_backward_consistency(f, vis, f, vis)
        self.assertEqual(result["points_with_enough_joint_frames"], 0)


if __name__ == "__main__":
    unittest.main()
