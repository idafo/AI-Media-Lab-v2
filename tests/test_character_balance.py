import math
import unittest
from engine.character import Bone, Skeleton, Pose
from engine.character.body_mechanics import BodyBalance, evaluate_body_balance


class BodyBalanceTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = Skeleton([
            Bone("root", None, 0.0),
            Bone("torso", "root", 1.0),
            Bone("foot_left", "root", 0.5, -math.pi / 4),
            Bone("foot_right", "root", 0.5, math.pi / 4),
        ])

    def test_center_of_mass_inside_support_interval_is_balanced(self):
        settings = BodyBalance({"torso": 1.0}, ("foot_left", "foot_right"))
        result = evaluate_body_balance(self.skeleton, Pose(), settings)
        self.assertTrue(result["balanced"])
        self.assertAlmostEqual(result["applied_root_shift"], 0.0)

    def test_outside_com_receives_bounded_root_correction(self):
        pose = Pose(angles={"torso": math.pi / 2})
        settings = BodyBalance({"torso": 1.0}, ("foot_left", "foot_right"),
                               max_root_shift=0.2)
        result = evaluate_body_balance(self.skeleton, pose, settings)
        self.assertAlmostEqual(result["applied_root_shift"], -0.2)
        self.assertFalse(result["balanced"])
        self.assertAlmostEqual(result["balance_error"], 0.3, places=6)

    def test_correction_can_be_disabled(self):
        pose = Pose(angles={"torso": math.pi / 2})
        settings = BodyBalance({"torso": 1.0}, ("foot_left", "foot_right"))
        result = evaluate_body_balance(self.skeleton, pose, settings,
                                       apply_correction=False)
        self.assertEqual(result["applied_root_shift"], 0.0)
        self.assertEqual(result["pose"], pose)

    def test_rejects_unknown_bones(self):
        settings = BodyBalance({"missing": 1.0}, ("foot_left",))
        with self.assertRaises(ValueError):
            evaluate_body_balance(self.skeleton, Pose(), settings)

    def test_rejects_invalid_mass_and_shift(self):
        with self.assertRaises(ValueError):
            BodyBalance({"torso": 0.0}, ("foot_left",))
        with self.assertRaises(ValueError):
            BodyBalance({"torso": 1.0}, ("foot_left",), max_root_shift=-1)


if __name__ == "__main__":
    unittest.main()
