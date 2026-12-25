import math
import unittest
from engine.character.ik import solve_two_bone_ik


class TwoBoneIKTests(unittest.TestCase):
    def test_reachable_target_preserves_bone_lengths(self):
        result = solve_two_bone_ik((0, 0), (1, 1), 1.0, 1.0)
        upper = math.dist(result["root"], result["elbow"])
        lower = math.dist(result["elbow"], result["end"])
        self.assertAlmostEqual(upper, 1.0, places=7)
        self.assertAlmostEqual(lower, 1.0, places=7)
        self.assertAlmostEqual(math.dist(result["end"], (1, 1)), 0.0, places=7)
        self.assertTrue(result["target_reached"])

    def test_unreachable_target_is_clamped(self):
        result = solve_two_bone_ik((0, 0), (5, 0), 1.0, 1.0)
        self.assertAlmostEqual(result["solved_distance"], 2.0, places=7)
        self.assertFalse(result["target_reached"])

    def test_bend_direction_mirrors_elbow(self):
        a = solve_two_bone_ik((0, 0), (1, 1), 1.0, 1.0, 1)
        b = solve_two_bone_ik((0, 0), (1, 1), 1.0, 1.0, -1)
        cross_a = (1.0 * a["elbow"][1]) - (1.0 * a["elbow"][0])
        cross_b = (1.0 * b["elbow"][1]) - (1.0 * b["elbow"][0])
        self.assertGreater(cross_a, 0)
        self.assertLess(cross_b, 0)

    def test_rejects_invalid_lengths_and_direction(self):
        with self.assertRaises(ValueError):
            solve_two_bone_ik((0, 0), (1, 0), 0, 1)
        with self.assertRaises(ValueError):
            solve_two_bone_ik((0, 0), (1, 0), 1, 1, 0)

    def test_zero_distance_is_stable(self):
        result = solve_two_bone_ik((0, 0), (0, 0), 1, 1)
        self.assertTrue(all(math.isfinite(v) for v in result["elbow"]))
        self.assertTrue(all(math.isfinite(v) for v in result["end"]))


if __name__ == "__main__":
    unittest.main()
