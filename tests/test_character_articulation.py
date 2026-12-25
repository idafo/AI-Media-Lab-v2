import unittest
from engine.character import Pose
from engine.character.articulation import BodyChannels, apply_body_articulation


class BodyArticulationTests(unittest.TestCase):
    def setUp(self):
        self.channels = BodyChannels(
            pelvis="pelvis", spine=("spine_1", "spine_2"), chest="chest",
            left_shoulder="shoulder_l", right_shoulder="shoulder_r")

    def test_torso_rotation_is_distributed_over_spine_and_chest(self):
        result = apply_body_articulation(Pose(), self.channels, torso_rotation=.9)
        for name in ("spine_1", "spine_2", "chest"):
            self.assertAlmostEqual(result.angles[name], .3)

    def test_pelvis_and_shoulders_receive_independent_channels(self):
        result = apply_body_articulation(
            Pose(), self.channels, pelvis_rotation=.2,
            shoulder_counter_rotation=-.15)
        self.assertAlmostEqual(result.angles["pelvis"], .2)
        self.assertAlmostEqual(result.angles["shoulder_l"], -.15)
        self.assertAlmostEqual(result.angles["shoulder_r"], -.15)

    def test_weight_shift_is_clamped(self):
        result = apply_body_articulation(
            Pose(root_offset=(.1, 0)), self.channels,
            weight_shift=.5, max_weight_shift=.12)
        self.assertAlmostEqual(result.root_offset[0], .22)

    def test_authored_pose_is_preserved_additively(self):
        source = Pose(angles={"spine_1": .4}, root_offset=(.02, .03))
        result = apply_body_articulation(source, self.channels, torso_rotation=.4)
        self.assertAlmostEqual(result.angles["spine_1"], .4 + .4/3)
        self.assertEqual(source.angles["spine_1"], .4)
        self.assertEqual(source.root_offset, (.02, .03))

    def test_rejects_duplicate_channels_and_non_finite_input(self):
        with self.assertRaises(ValueError):
            BodyChannels("pelvis", ("spine",), "spine")
        with self.assertRaises(ValueError):
            apply_body_articulation(Pose(), self.channels, torso_rotation=float("nan"))


if __name__ == "__main__":
    unittest.main()
