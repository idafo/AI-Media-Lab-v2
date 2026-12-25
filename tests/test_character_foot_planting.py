import math
import unittest
from engine.character import Bone, Skeleton, Pose
from engine.character.foot_planting import LegChain, FootPlant, apply_foot_planting


class FootPlantingTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = Skeleton([
            Bone("root", None, 0.0),
            Bone("hip_l", "root", 0.0),
            Bone("thigh_l", "hip_l", 1.0),
            Bone("shin_l", "thigh_l", 1.0),
            Bone("hip_r", "root", 0.0),
            Bone("thigh_r", "hip_r", 1.0),
            Bone("shin_r", "thigh_r", 1.0),
        ], root_position=(0.0, 1.0))
        self.left = LegChain("thigh_l", "shin_l", 1)
        self.right = LegChain("thigh_r", "shin_r", -1)

    def test_both_feet_reach_planted_targets(self):
        planting = FootPlant(self.left, self.right, (-0.5, -0.5), (0.5, -0.5))
        result = apply_foot_planting(self.skeleton, Pose(), planting)
        self.assertLess(result["left_error"], 1e-6)
        self.assertLess(result["right_error"], 1e-6)
        self.assertTrue(result["left_planted"])
        self.assertTrue(result["right_planted"])

    def test_zero_weight_does_not_claim_foot_is_planted(self):
        planting = FootPlant(self.left, self.right, (-0.5, -0.5), (0.5, -0.5),
                             left_weight=0.0, right_weight=0.0)
        result = apply_foot_planting(self.skeleton, Pose(), planting)
        self.assertFalse(result["left_planted"])
        self.assertFalse(result["right_planted"])

    def test_rejects_invalid_weight_and_target(self):
        with self.assertRaises(ValueError):
            FootPlant(self.left, self.right, (0, 0), (1, 0), left_weight=2)
        with self.assertRaises(ValueError):
            FootPlant(self.left, self.right, (float("nan"), 0), (1, 0))

    def test_rejects_invalid_leg_chain(self):
        with self.assertRaises(ValueError):
            LegChain("same", "same")


if __name__ == "__main__":
    unittest.main()
