import unittest
import numpy as np
from engine.media.tracking_fusion import fuse_step, source_coordinates

class TestTrackingFusion(unittest.TestCase):
    def test_agreement_and_disagreement(self):
        xy, visible, verified, residual = fuse_step(
            [[10, 10], [20, 20]], [True, True],
            [[11, 10], [40, 20]], [True, True])
        np.testing.assert_array_equal(verified, [True, False])
        np.testing.assert_array_equal(visible, [True, True])
        np.testing.assert_allclose(residual, [1, 20])
        np.testing.assert_allclose(xy, [[10, 10], [20, 20]])

    def test_missing_evidence(self):
        xy, visible, verified, residual = fuse_step(
            [[1, 2], [3, 4]], [False, True],
            [[1, 2], [np.nan, 4]], [True, True])
        self.assertTrue(np.isnan(xy[0]).all())
        self.assertFalse(verified.any())
        self.assertTrue(np.isnan(residual).all())

    def test_resize(self):
        np.testing.assert_allclose(
            source_coordinates([[0, 0], [511, 255]], (256, 512), (1080, 1920)),
            [[1.375, 1.609375], [1917.625, 1077.390625]])

    def test_bad_shape(self):
        with self.assertRaises(ValueError):
            fuse_step([[1, 2]], [True], [[1, 2]], [True, False])
