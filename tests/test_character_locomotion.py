import math
import unittest
from engine.character.gait import GaitConfig,evaluate_gait
from engine.character.weight_transfer import evaluate_weight_transfer
from engine.character.head import stabilize_head
from engine.character.inertia import smooth_channel,smooth_angles
from engine.character.coordinator import evaluate_locomotion
from engine.character.pose import Pose


class LocomotionTests(unittest.TestCase):
    def test_gait_is_periodic_and_has_two_feet(self):
        cfg=GaitConfig()
        a=evaluate_gait(.2,cfg); b=evaluate_gait(1.2,cfg)
        self.assertEqual(a["feet"].keys(),{"left","right"})
        for side in ("left","right"):
            for x,y in zip(a["feet"][side]["target"],b["feet"][side]["target"]):
                self.assertAlmostEqual(x,y,places=7)

    def test_swing_foot_lifts_and_stance_foot_stays_on_ground(self):
        cfg=GaitConfig()
        samples=[evaluate_gait(t,cfg) for t in (.0,.2,.4,.7,.9)]
        self.assertTrue(any(v["feet"]["left"]["target"][1]>0 for v in samples))
        self.assertTrue(any(v["feet"]["left"]["stance"] for v in samples))

    def test_weight_transfer_is_normalized(self):
        for t in (0,.1,.25,.5,.75):
            w=evaluate_weight_transfer(t)
            self.assertAlmostEqual(w["left"]+w["right"],1.0)

    def test_head_compensates_torso_rotation(self):
        pose=stabilize_head(Pose(), "head", .4)
        self.assertAlmostEqual(pose.angles["head"],-.4)

    def test_head_compensation_is_clamped(self):
        pose=stabilize_head(Pose(), "head", 2.0)
        self.assertAlmostEqual(pose.angles["head"],-.65)

    def test_inertia_moves_toward_target_without_overshoot(self):
        value=smooth_channel(0,1,.1,10)
        self.assertGreater(value,0); self.assertLess(value,1)

    def test_angular_inertia_uses_shortest_path(self):
        out=smooth_angles({"arm":math.pi-.1},{"arm":-math.pi+.1},.1,10)
        self.assertGreater(out["arm"],math.pi-.1)

    def test_coordinator_returns_consistent_bundle(self):
        result=evaluate_locomotion(.2,head_pose=Pose(),head_bone="head",
                                   torso_rotation=.2,delta_time=.1)
        self.assertIn("left",result["gait"]["feet"])
        self.assertAlmostEqual(result["weight_transfer"]["left"]+result["weight_transfer"]["right"],1)
        self.assertLess(result["pose"].angles["head"],0)


if __name__=="__main__":
    unittest.main()
