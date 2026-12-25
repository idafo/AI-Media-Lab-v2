import math
import unittest
from engine.character import Bone, Skeleton, Pose
from engine.character.controller import LimbControl, apply_limb_control
from engine.character.rig import solve_rig


class LimbControllerTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = Skeleton([
            Bone("root", None, 0.0),
            Bone("upper", "root", 1.0),
            Bone("lower", "upper", 1.0),
        ])

    def test_full_ik_places_hand_on_reachable_target(self):
        target = (1.0, 1.0)
        result = apply_limb_control(
            self.skeleton, Pose(), LimbControl("upper", "lower", target, 1, 1.0)
        )
        rig = solve_rig(self.skeleton, result["pose"])
        self.assertAlmostEqual(math.dist(rig["lower"]["end"], target), 0.0, places=7)

    def test_zero_weight_preserves_fk_angles(self):
        pose = Pose(angles={"upper": 0.3, "lower": -0.7})
        result = apply_limb_control(
            self.skeleton, pose, LimbControl("upper", "lower", (1, 1), 1, 0.0)
        )
        self.assertAlmostEqual(result["pose"].angles["upper"], 0.3)
        self.assertAlmostEqual(result["pose"].angles["lower"], -0.7)

    def test_half_weight_produces_intermediate_pose(self):
        target = (1.0, 1.0)
        full = apply_limb_control(
            self.skeleton, Pose(), LimbControl("upper", "lower", target, 1, 1.0)
        )["pose"]
        half = apply_limb_control(
            self.skeleton, Pose(), LimbControl("upper", "lower", target, 1, 0.5)
        )["pose"]
        self.assertNotAlmostEqual(half.angles["upper"], 0.0)
        self.assertNotAlmostEqual(half.angles["upper"], full.angles["upper"])

    def test_rejects_non_child_bone_pair(self):
        skeleton = Skeleton([
            Bone("root", None, 1), Bone("upper", "root", 1),
            Bone("other", "root", 1),
        ])
        with self.assertRaises(ValueError):
            apply_limb_control(skeleton, Pose(),
                               LimbControl("upper", "other", (1, 1)))

    def test_rejects_invalid_weight(self):
        with self.assertRaises(ValueError):
            LimbControl("upper", "lower", (1, 1), 1, 1.1)


if __name__ == "__main__":
    unittest.main()
