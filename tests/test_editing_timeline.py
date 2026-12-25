import unittest
from engine.editing import EditTimeline, MediaAsset, Shot


class TimelineModelTests(unittest.TestCase):
    def setUp(self):
        self.asset = MediaAsset("scene-a", "footage/scene-a.mp4", "a" * 64,
                                10000, 1, 1000, 24000, 1001)

    def test_source_pts_time_base_determine_duration(self):
        self.assertEqual(Shot("scene-a", 1000, 3000, 0).duration_frames(self.asset, 60), 120)

    def test_playback_rate_defaults_to_real_time(self):
        shot = Shot("scene-a", 0, 2000, 0)
        self.assertEqual(shot.playback_rate, 1.0)
        self.assertEqual(shot.duration_frames(self.asset, 60), 120)

    def test_json_round_trip(self):
        timeline = EditTimeline(60, 1, (self.asset,), (
            Shot("scene-a", 0, 2000, 0, label="action"),
            Shot("scene-a", 3000, 5000, 120, label="reaction"),
        ))
        self.assertEqual(EditTimeline.from_json(timeline.to_json()), timeline)
        self.assertEqual(timeline.duration_frames, 240)

    def test_rejects_unknown_source(self):
        with self.assertRaisesRegex(ValueError, "unknown asset"):
            EditTimeline(60, 1, (self.asset,), (Shot("missing", 0, 100, 0),))

    def test_rejects_source_range_past_asset_duration(self):
        with self.assertRaisesRegex(ValueError, "exceeds source duration"):
            EditTimeline(60, 1, (self.asset,), (Shot("scene-a", 0, 10001, 0),))

    def test_rejects_overlapping_timeline_shots(self):
        with self.assertRaisesRegex(ValueError, "overlaps"):
            EditTimeline(60, 1, (self.asset,), (
                Shot("scene-a", 0, 2000, 0), Shot("scene-a", 3000, 5000, 100)))

    def test_rejects_invalid_playback_rate(self):
        with self.assertRaisesRegex(ValueError, "playback_rate"):
            Shot("scene-a", 0, 100, 0, playback_rate=0)

    def test_shot_can_anchor_to_selected_beat_frame(self):
        self.assertEqual(Shot("scene-a", 0, 1000, 60, anchor_frame=60).anchor_frame, 60)


if __name__ == "__main__":
    unittest.main()
