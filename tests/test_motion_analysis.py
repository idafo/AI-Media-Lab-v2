import unittest
import numpy as np

from engine.media.motion import analyze_optical_flow


class OpticalFlowTests(unittest.TestCase):
    def setUp(self):
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("OpenCV is optional")

    def test_static_frames_have_near_zero_motion(self):
        frames = np.zeros((3, 48, 64, 3), dtype=np.uint8)
        result = analyze_optical_flow(frames, 4.0)
        self.assertLess(max(result.camera_speed), 0.1)
        self.assertLess(max(result.local_motion_p90), 0.1)

    def test_camera_translation_is_captured_by_affine_model(self):
        rng = np.random.default_rng(7)
        base = rng.integers(0, 256, (96, 128, 3), dtype=np.uint8)
        frames = [base]
        for shift in (2, 4):
            shifted = np.roll(base, shift, axis=1)
            frames.append(shifted)
        result = analyze_optical_flow(np.stack(frames), 4.0)
        self.assertGreater(max(result.camera_speed), 1.0)
        self.assertGreater(max(result.camera_inlier_ratio), 0.1)

    def test_local_object_motion_leaves_residual(self):
        base = np.zeros((64, 64, 3), dtype=np.uint8)
        frames = []
        for shift in (0, 2, 4):
            frame = base.copy()
            frame[16:40, 16+shift:40+shift] = 255
            frames.append(frame)
        result = analyze_optical_flow(np.stack(frames), 4.0)
        self.assertGreater(max(result.local_motion_p90), 0.0)

    def test_rejects_invalid_input(self):
        with self.assertRaises(ValueError):
            analyze_optical_flow(np.zeros((1, 32, 32, 3)), 4.0)
        with self.assertRaises(ValueError):
            analyze_optical_flow(np.zeros((2, 32, 32, 3)), 0.0)


if __name__ == "__main__":
    unittest.main()
