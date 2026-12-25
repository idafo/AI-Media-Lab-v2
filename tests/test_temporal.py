"""Synthetic adjacent-frame continuity checks; no footage or rendering required."""
import unittest
import numpy as np

from engine.graph import REGISTRY
import effects


class TemporalContinuityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        h, w = 64, 96
        y, x = np.mgrid[:h, :w]
        base = np.zeros((h, w, 3), dtype=np.float32)
        base[..., 0] = np.clip(x / (w - 1), 0, 1) * 0.35
        base[..., 1] = np.clip(y / (h - 1), 0, 1) * 0.25
        base[18:46, 28:68] += np.array([0.45, 0.35, 0.2], dtype=np.float32)
        cls.rgb = base.clip(0, 1)

    def assert_adjacent_frames_continuous(self, first, second, limit=0.08):
        self.assertEqual(first.shape, second.shape)
        self.assertTrue(np.isfinite(first).all())
        self.assertTrue(np.isfinite(second).all())
        self.assertGreaterEqual(float(first.min()), 0)
        self.assertLessEqual(float(first.max()), 1)
        self.assertGreaterEqual(float(second.min()), 0)
        self.assertLessEqual(float(second.max()), 1)
        mean_delta = float(np.mean(np.abs(second - first)))
        self.assertLess(mean_delta, limit, f"mean adjacent-frame delta too large: {mean_delta}")

    def test_turbulence_changes_smoothly_with_phase(self):
        effect = REGISTRY["turbulent_displacement"]
        a = effect(self.rgb, phase=0.4, scale=3, strength=0.002, seed=17)
        b = effect(self.rgb, phase=0.41, scale=3, strength=0.002, seed=17)
        self.assert_adjacent_frames_continuous(a, b)

    def test_shockwave_changes_smoothly_with_radius(self):
        effect = REGISTRY["shockwave"]
        a = effect(self.rgb, radius=0.3, width=0.1, strength=0.002)
        b = effect(self.rgb, radius=0.305, width=0.1, strength=0.002)
        self.assert_adjacent_frames_continuous(a, b)

    def test_energy_trail_changes_smoothly_with_progress(self):
        effect = REGISTRY["energy_trails"]
        params = dict(path=[[0.1, 0.8], [0.5, 0.5], [0.9, 0.2]], tail=0.32)
        a = effect(self.rgb, progress=0.5, **params)
        b = effect(self.rgb, progress=0.51, **params)
        self.assert_adjacent_frames_continuous(a, b)

    def test_particles_change_smoothly_between_nearby_times(self):
        effect = REGISTRY["procedural_particles"]
        params = dict(count=55, seed=23, lifetime=0.72)
        a = effect(self.rgb, time=0.4, **params)
        b = effect(self.rgb, time=0.41, **params)
        self.assert_adjacent_frames_continuous(a, b, limit=0.1)


if __name__ == "__main__":
    unittest.main()
