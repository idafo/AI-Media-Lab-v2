import unittest
import numpy as np

from engine.keys import evaluate
from engine.graph import REGISTRY, compose
from effects.deep_glow import blur
import effects


class KeyframeTests(unittest.TestCase):
    def test_linear_scalar_and_vector(self):
        self.assertAlmostEqual(evaluate({"keys": [[0, 0], [2, 10]]}, 1), 5)
        np.testing.assert_allclose(evaluate({"keys": [[0, [0, 2]], [2, [4, 6]]]}, 1), [2, 4])

    def test_hold_and_exact_key(self):
        spec = {"keys": [[0, 2, "hold"], [1, 8], [2, 10]]}
        self.assertEqual(evaluate(spec, .5), 2)
        self.assertEqual(evaluate(spec, 1), 8)
        self.assertEqual(evaluate(spec, 5), 10)

    def test_reject_duplicate_times(self):
        with self.assertRaises(ValueError):
            evaluate({"keys": [[0, 0], [0, 1]]}, .5)


class BlurTests(unittest.TestCase):
    def test_preserves_constant_field(self):
        image = np.full((9, 13), .37, dtype=np.float32)
        np.testing.assert_allclose(blur(image, 2), image, atol=1e-6)

    def test_impulse_response_is_centered_and_symmetric(self):
        image = np.zeros((9, 9), dtype=np.float32)
        image[4, 4] = 1
        result = blur(image, 1)
        self.assertEqual(np.unravel_index(np.argmax(result), result.shape), (4, 4))
        np.testing.assert_allclose(result, result[::-1, :], atol=1e-7)
        np.testing.assert_allclose(result, result[:, ::-1], atol=1e-7)


class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rgb = np.zeros((32, 48, 3), dtype=np.uint8)
        cls.rgb[8:24, 12:36] = (220, 150, 70)

    def test_effect_registry_loaded(self):
        expected = {"deep_glow", "shine", "saber", "optical_flares", "edge_rays",
                    "light_sweep", "turbulent_displacement", "shockwave",
                    "energy_trails", "procedural_particles", "dark_hit"}
        self.assertTrue(expected.issubset(REGISTRY))

    def test_graph_is_shape_and_dtype_stable(self):
        graph = {"nodes": [
            {"effect": "deep_glow", "opacity": 0.7,
             "params": {"threshold": 0.2, "radius": 0.08}},
            {"effect": "saber", "opacity": 0.5,
             "params": {"path": [[0.1, 0.5], [0.9, 0.5]], "width": 0.02}},
        ]}
        result = compose(self.rgb, graph, 0.5)
        self.assertEqual(result.shape, self.rgb.shape)
        self.assertEqual(result.dtype, np.uint8)
        self.assertGreater(np.abs(result.astype(int) - self.rgb.astype(int)).sum(), 0)

    def test_deterministic_particle_and_turbulence(self):
        particles = REGISTRY["procedural_particles"]
        a = particles(self.rgb.astype(np.float32) / 255, count=8, seed=41)
        b = particles(self.rgb.astype(np.float32) / 255, count=8, seed=41)
        np.testing.assert_array_equal(a, b)
        turbulence = REGISTRY["turbulent_displacement"]
        a = turbulence(self.rgb.astype(np.float32) / 255, phase=.7, seed=9)
        b = turbulence(self.rgb.astype(np.float32) / 255, phase=.7, seed=9)
        np.testing.assert_array_equal(a, b)

    def test_all_effects_return_finite_rgb_layers(self):
        base = self.rgb.astype(np.float32) / 255
        calls = [
            ("deep_glow", dict(radius=.08)),
            ("shine", dict(source=(.5, .5), length=.3, samples=4)),
            ("saber", dict(path=[[.1, .5], [.9, .5]], width=.02)),
            ("optical_flares", dict(source=(.5, .5), size=.15)),
            ("edge_rays", dict(source=(.5, .5), length=.2, samples=4)),
            ("light_sweep", dict(position=.5, width=.1)),
            ("turbulent_displacement", dict(phase=.4, scale=3, strength=.002)),
            ("shockwave", dict(radius=.3, width=.1, strength=.002)),
            ("energy_trails", dict(path=[[.1, .8], [.5, .5], [.9, .2]], progress=.8)),
            ("procedural_particles", dict(count=8, seed=2)),
            ("dark_hit", dict()),
        ]
        for name, kwargs in calls:
            with self.subTest(effect=name):
                out = REGISTRY[name](base, **kwargs)
                self.assertEqual(out.shape, base.shape)
                self.assertTrue(np.isfinite(out).all())
                self.assertGreaterEqual(float(out.min()), 0)
                self.assertLessEqual(float(out.max()), 1)

    def test_zero_mask_leaves_frame_unchanged(self):
        graph = {"nodes": [{"effect": "dark_hit", "mode": "normal", "mask": "zero"}]}
        result = compose(self.rgb, graph, 0, masks={"zero": np.zeros(self.rgb.shape[:2], np.float32)})
        np.testing.assert_array_equal(result, self.rgb)

    def test_full_mask_applies_effect(self):
        graph = {"nodes": [{"effect": "dark_hit", "mode": "normal", "mask": "full"}]}
        result = compose(self.rgb, graph, 0, masks={"full": np.ones(self.rgb.shape[:2], np.float32)})
        self.assertFalse(np.array_equal(result, self.rgb))

    def test_rejects_bad_masks(self):
        graph = {"nodes": [{"effect": "dark_hit", "mode": "normal", "mask": "bad"}]}
        with self.assertRaisesRegex(ValueError, "mask dimensions"):
            compose(self.rgb, graph, 0, masks={"bad": np.zeros((3, 3), np.float32)})
        with self.assertRaisesRegex(ValueError, "mask must contain finite"):
            compose(self.rgb, graph, 0, masks={"bad": np.full(self.rgb.shape[:2], np.nan, np.float32)})

    def test_rejects_unknown_effect_and_invalid_input(self):
        with self.assertRaisesRegex(ValueError, "unknown effect"):
            compose(self.rgb, {"nodes": [{"effect": "missing"}]}, 0)
        with self.assertRaisesRegex(ValueError, "uint8"):
            compose(self.rgb.astype(np.float32), {"nodes": []}, 0)


    def test_turbulence_opencv_matches_numpy_when_available(self):
        import effects.turbulent_displacement as module
        if module._cv2 is None:
            self.skipTest("OpenCV is not installed")
        base = self.rgb.astype(np.float32) / 255
        numpy_out = module.turbulence(base, phase=.37, scale=4, strength=.003, seed=13, backend="numpy")
        cv_out = module.turbulence(base, phase=.37, scale=4, strength=.003, seed=13, backend="opencv")
        # cv2.remap INTER_LINEAR quantizes map fractions to 1/32-pixel steps;
        # the NumPy reference uses full float32 fractions. Bound that known
        # interpolation difference instead of requiring bit-identical output.
        max_error = float(np.max(np.abs(cv_out - numpy_out)))
        self.assertLessEqual(max_error, 1.0 / 64.0 + 1e-6)

    def test_turbulence_auto_backend_matches_selected_backend(self):
        import effects.turbulent_displacement as module
        base = self.rgb.astype(np.float32) / 255
        auto_out = module.turbulence(base, phase=.23, scale=3, strength=.002, seed=5, backend="auto")
        selected = "opencv" if module._cv2 is not None else "numpy"
        selected_out = module.turbulence(base, phase=.23, scale=3, strength=.002, seed=5, backend=selected)
        np.testing.assert_array_equal(auto_out, selected_out)


    def test_shockwave_radial_geometry_cache_is_reused_and_bounded(self):
        import effects.shockwave as module
        module._radial_geometry.cache_clear()
        base = self.rgb.astype(np.float32) / 255
        first = module.shockwave(base, center=(.5, .5), radius=.25)
        second = module.shockwave(base, center=(.5, .5), radius=.35)
        np.testing.assert_array_equal(first, module.shockwave(base, center=(.5, .5), radius=.25))
        info = module._radial_geometry.cache_info()
        self.assertGreaterEqual(info.hits, 2)
        self.assertLessEqual(info.currsize, 2)
        self.assertEqual(first.shape, second.shape)

    def test_shockwave_cache_handles_different_centers(self):
        import effects.shockwave as module
        module._radial_geometry.cache_clear()
        base = self.rgb.astype(np.float32) / 255
        a = module.shockwave(base, center=(.5, .5))
        b = module.shockwave(base, center=(.4, .6))
        self.assertFalse(np.array_equal(a, b))
        self.assertLessEqual(module._radial_geometry.cache_info().currsize, 2)


    def test_deep_glow_opencv_final_resize_matches_numpy(self):
        import effects.deep_glow as module
        if module._cv2 is None:
            self.skipTest("OpenCV is not installed")
        rng = np.random.default_rng(42)
        halo = rng.random((17, 25), dtype=np.float32)
        color = (1.0, .68, .34)
        expected = module.tint(module.resize(halo, (32, 48)), color, 1.15)
        actual = module._resize_and_tint(halo, (32, 48), color, 1.15)
        np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=0)
        self.assertTrue(np.isfinite(actual).all())

    def test_deep_glow_numpy_fallback_is_available(self):
        import effects.deep_glow as module
        original = module._cv2
        try:
            module._cv2 = None
            halo = np.full((9, 13), .4, dtype=np.float32)
            actual = module._resize_and_tint(halo, (18, 26), (1, .68, .34), 1.0)
            self.assertEqual(actual.shape, (18, 26, 3))
            self.assertTrue(np.isfinite(actual).all())
        finally:
            module._cv2 = original


    def test_energy_trails_opencv_resize_matches_numpy(self):
        import effects.energy_trails as module
        if module._cv2 is None:
            self.skipTest("OpenCV is not installed")
        base = np.zeros((40, 64, 3), dtype=np.float32)
        kwargs = dict(path=((.2, .6), (.5, .4), (.8, .5)), progress=.72, tail=.32, width=.004, gain=.9)
        actual = module.trail(base, **kwargs)
        original = module._cv2
        try:
            module._cv2 = None
            expected = module.trail(base, **kwargs)
        finally:
            module._cv2 = original
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)

    def test_energy_trails_fused_composition_matches_reference(self):
        import effects.energy_trails as module
        rng = np.random.default_rng(7)
        field = rng.random((24, 32), dtype=np.float32)
        halo = rng.random((24, 32), dtype=np.float32) * .2
        expected = module.tint(field + halo, (.32, .7, 1), .9)
        actual = module._compose_halo(field.copy(), halo, (.32, .7, 1), .9, True)
        np.testing.assert_allclose(actual, expected, atol=1e-7, rtol=0)

    def test_energy_trails_numpy_fallback_is_available(self):
        import effects.energy_trails as module
        original = module._cv2
        try:
            module._cv2 = None
            base = np.zeros((40, 64, 3), dtype=np.float32)
            out = module.trail(base)
            self.assertEqual(out.shape, base.shape[:2] + (3,))
            self.assertTrue(np.isfinite(out).all())
        finally:
            module._cv2 = original


    def test_particles_opencv_resize_matches_numpy(self):
        import effects.procedural_particles as module
        if module._cv2 is None:
            self.skipTest("OpenCV is not installed")
        rng = np.random.default_rng(19)
        halo = rng.random((20, 32), dtype=np.float32)
        expected = module.resize(halo, (40, 64))
        actual = module._resize_halo(halo, (40, 64))
        np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
        self.assertTrue(np.isfinite(actual).all())

    def test_particles_numpy_fallback_is_available(self):
        import effects.procedural_particles as module
        original = module._cv2
        try:
            module._cv2 = None
            base = np.zeros((40, 64, 3), dtype=np.float32)
            out = module.sparks(base, count=8, seed=3)
            self.assertEqual(out.shape, base.shape)
            self.assertTrue(np.isfinite(out).all())
        finally:
            module._cv2 = original


    def test_tint_single_pass_matches_reference(self):
        from effects.deep_glow import tint
        rng = np.random.default_rng(2026)
        field = rng.random((31, 47), dtype=np.float32) * 1.4
        for color, gain in [
            ((1.0, .68, .34), 1.0),
            ((.32, .7, 1.0), 1.35),
            ((1.4, .2, .05), 2.4),
            ((.5, .5, .5), 0.0),
        ]:
            with self.subTest(color=color, gain=gain):
                reference = np.clip(
                    (field[..., None] * np.asarray(color, dtype=np.float32))
                    * np.float32(gain), 0, 1
                )
                actual = tint(field, color, gain)
                np.testing.assert_allclose(actual, reference, atol=1e-7, rtol=0)
                self.assertEqual(actual.dtype, np.float32)
                self.assertTrue(np.isfinite(actual).all())


    def test_blur_opencv_matches_numpy(self):
        import effects.deep_glow as module
        if module._cv2 is None:
            self.skipTest("OpenCV is not installed")
        rng = np.random.default_rng(20261224)
        for shape in ((9, 13), (32, 48), (5, 7)):
            field = rng.random(shape, dtype=np.float32)
            for radius in (1, 2, 4):
                with self.subTest(shape=shape, radius=radius):
                    expected = module.blur(field.copy(), radius, backend="numpy")
                    actual = module.blur(field.copy(), radius, backend="opencv")
                    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=0)
                    self.assertEqual(actual.dtype, np.float32)
                    self.assertTrue(np.isfinite(actual).all())

    def test_blur_auto_uses_validated_backend(self):
        import effects.deep_glow as module
        rng = np.random.default_rng(12)
        field = rng.random((17, 25), dtype=np.float32)
        auto = module.blur(field.copy(), 2, backend="auto")
        selected = "opencv" if module._cv2 is not None else "numpy"
        expected = module.blur(field.copy(), 2, backend=selected)
        np.testing.assert_array_equal(auto, expected)

    def test_blur_numpy_fallback_when_opencv_unavailable(self):
        import effects.deep_glow as module
        original = module._cv2
        try:
            module._cv2 = None
            field = np.full((9, 13), .37, dtype=np.float32)
            actual = module.blur(field, 2, backend="auto")
            np.testing.assert_allclose(actual, field, atol=1e-6)
            self.assertEqual(actual.dtype, np.float32)
        finally:
            module._cv2 = original


if __name__ == "__main__":
    unittest.main()
