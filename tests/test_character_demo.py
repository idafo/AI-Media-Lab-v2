import unittest
import json
from engine.character.demo import build_demo_character, build_demo_animation


class CharacterDemoTests(unittest.TestCase):
    def test_demo_skeleton_has_single_connected_hierarchy(self):
        skeleton = build_demo_character()
        ordered = skeleton.topological_order()
        self.assertEqual(len(ordered), 14)
        self.assertEqual(sum(b.parent is None for b in ordered), 1)

    def test_animation_manifest_is_json_compatible_and_loop_closed(self):
        manifest = build_demo_animation(fps=12, duration_seconds=1.0)
        self.assertEqual(manifest["schema"], "ai-media-lab.character-animation.v1")
        self.assertEqual(len(manifest["frames"]), 13)
        json.dumps(manifest)
        first, last = manifest["frames"][0], manifest["frames"][-1]
        self.assertEqual(first["angles"], last["angles"])
        self.assertEqual(first["root_offset"], last["root_offset"])
        self.assertEqual(first["bones"], last["bones"])
        self.assertEqual(last["time_seconds"], manifest["duration_seconds"])

    def test_rejects_invalid_timing(self):
        with self.assertRaises(ValueError):
            build_demo_animation(fps=0)
        with self.assertRaises(ValueError):
            build_demo_animation(duration_seconds=0)
        self.assertEqual(len(build_demo_animation(fps=1, duration_seconds=0.01)["frames"]), 2)


if __name__ == "__main__":
    unittest.main()
