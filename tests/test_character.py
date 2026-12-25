import unittest
import math
from engine.character import Bone, Skeleton, Pose, MotionClip, evaluate_pose, solve_rig
from engine.character.blender_bridge import rig_manifest


class SkeletonTests(unittest.TestCase):
    def setUp(self):
        self.skeleton = Skeleton([
            Bone("root", None, .2),
            Bone("upper_arm", "root", .3),
            Bone("forearm", "upper_arm", .25),
        ], root_position=(.5, .5))

    def test_forward_kinematics_chain(self):
        result = solve_rig(self.skeleton, Pose(angles={"upper_arm": 0, "forearm": math.pi/2}))
        self.assertAlmostEqual(result["upper_arm"]["end"][0], 1.0)
        self.assertAlmostEqual(result["forearm"]["end"][0], 1.0)
        self.assertAlmostEqual(result["forearm"]["end"][1], .75)

    def test_pose_motion_uses_existing_keyframes(self):
        clip = MotionClip(1.0, {"upper_arm": {"keys": [[0, 0], [1, math.pi]]}},
                          {"keys": [[0, [0, 0]], [1, [.1, .2]]]})
        pose = evaluate_pose(clip, .5)
        self.assertAlmostEqual(pose.angles["upper_arm"], math.pi/2)
        self.assertAlmostEqual(pose.root_offset[0], .05)

    def test_time_clamps_to_clip(self):
        clip = MotionClip(1.0, {"root": {"keys": [[0, 0], [1, 1]]}})
        self.assertEqual(evaluate_pose(clip, 3).angles["root"], 1)

    def test_rejects_parent_cycle(self):
        with self.assertRaises(ValueError):
            Skeleton([Bone("a", "b", 1), Bone("b", "a", 1)])

    def test_blender_manifest_is_serializable(self):
        manifest = rig_manifest(self.skeleton, Pose(), .25)
        self.assertEqual(manifest["schema"], "ai-media-lab.character-rig.v1")
        self.assertEqual(len(manifest["bones"]), 3)


if __name__ == "__main__":
    unittest.main()
